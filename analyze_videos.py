import argparse
from collections import defaultdict
import csv
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import cv2
from ultralytics import YOLO

from fridge_counter import Box, MultiZoneFridgeCounter


CLASS_FRIDGE = "fridge_box"
CLASS_ZONE = "cargo_opening"
CLASS_PLATE = "license_plate"


@dataclass
class CountEvent:
    video: str
    track_id: int
    zone_id: str
    frame_index: int
    fridge_box: Box
    zone_box: Box
    confidence: float
    event_frame_path: str


@dataclass
class PlateEvent:
    video: str
    frame_index: int
    crop_path: str
    confidence: float
    text: str
    raw_text: str
    ocr_confidence: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count loaded fridges and crop license plates from videos.")
    parser.add_argument("--model", default="runs/detect/runs/loading_v1-2/weights/best.pt")
    parser.add_argument("--videos", nargs="+", default=["video.mp4", "video2.mp4"])
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--vid-stride", type=int, default=3)
    parser.add_argument("--device", default="0")
    parser.add_argument("--ocr", action="store_true", help="Use easyocr if installed.")
    parser.add_argument("--max-plate-crops", type=int, default=200)
    parser.add_argument("--duplicate-window-frames", type=int, default=300)
    parser.add_argument("--duplicate-center-distance", type=float, default=160.0)
    return parser.parse_args()


def load_ocr_reader(enabled: bool):
    if not enabled:
        return None
    try:
        import easyocr
    except ImportError:
        return None
    return easyocr.Reader(["en"], gpu=True)


def sorted_zones(detections: Iterable[tuple[str, Optional[int], Box, float]]) -> list[tuple[str, Box]]:
    zones = [(box, conf) for name, _, box, conf in detections if name == CLASS_ZONE]
    zones.sort(key=lambda item: item[0].center[0])
    return [(f"truck_{index + 1}", box) for index, (box, _) in enumerate(zones)]


def safe_crop(image, box: Box, margin_ratio: float = 0.0):
    height, width = image.shape[:2]
    margin_x = (box.x2 - box.x1) * margin_ratio
    margin_y = (box.y2 - box.y1) * margin_ratio
    x1 = max(0, min(width - 1, int(box.x1 - margin_x)))
    y1 = max(0, min(height - 1, int(box.y1 - margin_y)))
    x2 = max(0, min(width, int(box.x2 + margin_x)))
    y2 = max(0, min(height, int(box.y2 + margin_y)))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def normalize_plate_text(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def prepare_ocr_crop(crop):
    scale = 4
    enlarged = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def ocr_crop(reader, crop) -> tuple[str, str, float]:
    if reader is None:
        return "", "", 0.0
    prepared = prepare_ocr_crop(crop)
    results = reader.readtext(
        prepared,
        detail=1,
        paragraph=False,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    )
    if not results:
        return "", "", 0.0

    raw_parts = [str(result[1]).strip() for result in results if str(result[1]).strip()]
    confidences = [float(result[2]) for result in results if str(result[1]).strip()]
    raw_text = " ".join(raw_parts)
    normalized_text = normalize_plate_text(raw_text)
    average_confidence = sum(confidences) / len(confidences) if confidences else 0.0
    return normalized_text, raw_text, average_confidence


def aggregate_ocr_results(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        text = normalize_plate_text(str(row.get("text", "")))
        if not text:
            continue
        grouped[text].append(float(row.get("ocr_confidence", 0.0) or 0.0))

    summaries = []
    for text, confidences in grouped.items():
        summaries.append(
            {
                "text": text,
                "count": len(confidences),
                "average_confidence": sum(confidences) / len(confidences),
                "max_confidence": max(confidences),
            }
        )
    return sorted(summaries, key=lambda item: (item["count"], item["average_confidence"]), reverse=True)


def draw_box(image, box: Box, color: tuple[int, int, int], label: str, thickness: int = 2) -> None:
    p1 = (int(box.x1), int(box.y1))
    p2 = (int(box.x2), int(box.y2))
    cv2.rectangle(image, p1, p2, color, thickness)
    cv2.putText(
        image,
        label,
        (p1[0], max(20, p1[1] - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )


def write_event_frame(
    image,
    event_path: Path,
    detections: list[tuple[str, Optional[int], Box, float]],
    zones: list[tuple[str, Box]],
    active_track_id: int,
    active_zone_id: str,
    counts_by_zone: dict[str, int],
) -> None:
    annotated = image.copy()
    for zone_id, zone_box in zones:
        color = (0, 255, 255) if zone_id == active_zone_id else (255, 180, 0)
        draw_box(annotated, zone_box, color, zone_id, thickness=3)

    for name, track_id, box, confidence in detections:
        if name == CLASS_FRIDGE:
            color = (0, 255, 0) if track_id == active_track_id else (80, 220, 80)
            draw_box(annotated, box, color, f"fridge id={track_id} {confidence:.2f}", thickness=3)
        elif name == CLASS_PLATE:
            draw_box(annotated, box, (255, 0, 255), f"plate {confidence:.2f}", thickness=2)

    summary = " | ".join(f"{zone_id}: {count}" for zone_id, count in sorted(counts_by_zone.items()))
    cv2.rectangle(annotated, (10, 10), (720, 60), (0, 0, 0), -1)
    cv2.putText(
        annotated,
        f"COUNT +1 -> {active_zone_id} | {summary}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(event_path), annotated)


def result_detections(result) -> list[tuple[str, Optional[int], Box, float]]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    class_ids = boxes.cls.cpu().numpy().astype(int)
    confidences = boxes.conf.cpu().numpy()
    xyxy = boxes.xyxy.cpu().numpy()
    track_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(class_ids)

    detections = []
    for class_id, track_id, coords, conf in zip(class_ids, track_ids, xyxy, confidences):
        name = result.names[int(class_id)]
        box = Box(float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))
        detections.append((name, None if track_id is None else int(track_id), box, float(conf)))
    return detections


def process_video(
    model: YOLO,
    video_path: Path,
    output_dir: Path,
    args: argparse.Namespace,
    ocr_reader,
) -> dict:
    video_output = output_dir / video_path.stem
    crop_output = video_output / "license_plate_crops"
    event_output = video_output / "count_event_frames"
    crop_output.mkdir(parents=True, exist_ok=True)
    event_output.mkdir(parents=True, exist_ok=True)

    counter = MultiZoneFridgeCounter(
        duplicate_window_frames=args.duplicate_window_frames,
        duplicate_center_distance=args.duplicate_center_distance,
    )
    count_events: list[CountEvent] = []
    plate_events: list[PlateEvent] = []
    saved_plate_crops = 0

    stream = model.track(
        source=str(video_path),
        stream=True,
        persist=True,
        tracker="botsort.yaml",
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        vid_stride=args.vid_stride,
        device=args.device,
        verbose=False,
    )

    for frame_index, result in enumerate(stream):
        detections = result_detections(result)
        zones = sorted_zones(detections)
        if not zones:
            continue

        for name, track_id, box, confidence in detections:
            if name == CLASS_FRIDGE and track_id is not None:
                zone_event = counter.update_track(track_id, box, zones, frame_index)
                if zone_event is not None:
                    zone_box = dict(zones)[zone_event.zone_id]
                    event_path = event_output / (
                        f"{video_path.stem}_event{len(count_events) + 1:04d}_"
                        f"{zone_event.zone_id}_track{track_id}_frame{frame_index:06d}.jpg"
                    )
                    write_event_frame(
                        result.orig_img,
                        event_path,
                        detections,
                        zones,
                        active_track_id=track_id,
                        active_zone_id=zone_event.zone_id,
                        counts_by_zone=counter.counts_by_zone,
                    )
                    count_events.append(
                        CountEvent(
                            video=video_path.name,
                            track_id=track_id,
                            zone_id=zone_event.zone_id,
                            frame_index=frame_index,
                            fridge_box=box,
                            zone_box=zone_box,
                            confidence=confidence,
                            event_frame_path=str(event_path),
                        )
                    )

            if name == CLASS_PLATE and saved_plate_crops < args.max_plate_crops:
                crop = safe_crop(result.orig_img, box, margin_ratio=0.25)
                if crop is None:
                    continue
                crop_path = crop_output / f"{video_path.stem}_frame{frame_index:06d}_{saved_plate_crops:04d}.jpg"
                cv2.imwrite(str(crop_path), crop)
                ocr_text, raw_text, ocr_confidence = ocr_crop(ocr_reader, crop)
                plate_events.append(
                    PlateEvent(
                        video=video_path.name,
                        frame_index=frame_index,
                        crop_path=str(crop_path),
                        confidence=confidence,
                        text=ocr_text,
                        raw_text=raw_text,
                        ocr_confidence=ocr_confidence,
                    )
                )
                saved_plate_crops += 1

    write_video_reports(video_output, count_events, plate_events)
    return {
        "video": video_path.name,
        "loaded_fridge_count": len(count_events),
        "loaded_fridge_count_by_truck": counter.counts_by_zone,
        "counted_track_ids": sorted(counter.counted_track_ids),
        "suppressed_duplicate_track_ids": sorted(counter.suppressed_duplicate_track_ids),
        "ignored_initial_inside_track_ids": sorted(counter.ignored_track_ids),
        "plate_crop_count": len(plate_events),
        "output_dir": str(video_output),
    }


def write_video_reports(video_output: Path, count_events: list[CountEvent], plate_events: list[PlateEvent]) -> None:
    video_output.mkdir(parents=True, exist_ok=True)

    with (video_output / "fridge_count_events.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "video",
                "track_id",
                "zone_id",
                "frame_index",
                "confidence",
                "fridge_box",
                "zone_box",
                "event_frame_path",
            ],
        )
        writer.writeheader()
        for event in count_events:
            row = asdict(event)
            row["fridge_box"] = json.dumps(asdict(event.fridge_box))
            row["zone_box"] = json.dumps(asdict(event.zone_box))
            writer.writerow(row)

    with (video_output / "license_plate_events.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "video",
                "frame_index",
                "crop_path",
                "confidence",
                "text",
                "raw_text",
                "ocr_confidence",
            ],
        )
        writer.writeheader()
        for event in plate_events:
            writer.writerow(asdict(event))

    plate_rows = [asdict(event) for event in plate_events]
    with (video_output / "license_plate_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["text", "count", "average_confidence", "max_confidence"])
        writer.writeheader()
        for row in aggregate_ocr_results(plate_rows):
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir or f"analysis_runs/{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    ocr_reader = load_ocr_reader(args.ocr)

    summaries = []
    for video in args.videos:
        summaries.append(process_video(model, Path(video), output_dir, args, ocr_reader))

    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summaries, file, ensure_ascii=False, indent=2)

    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
