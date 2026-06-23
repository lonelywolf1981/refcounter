from __future__ import annotations

import csv
import json
import queue
import re
import shutil
import threading
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from fridge_counter import Box


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT_DIR / "selected_models" / "ch04_030626_150626_v3_yolo11s_736.engine"
VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4"}
MODEL_EXTENSIONS = {".engine", ".pt"}
CLASS_FRIDGE = "fridge_box"
CLASS_ZONE = "cargo_opening"
CLASS_PLATE = "license_plate"
UID_CANDIDATE_LOG = ROOT_DIR / "logs" / "uid_candidates.csv"


def _relative_posix(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def discover_files(root: Path, extensions: set[str]) -> list[str]:
    root = root.resolve()
    return sorted(
        _relative_posix(root, path)
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )


def discover_videos(root: Path = ROOT_DIR) -> list[str]:
    return discover_files(root, VIDEO_EXTENSIONS)


def discover_models(root: Path = ROOT_DIR) -> list[str]:
    return discover_files(root, MODEL_EXTENSIONS)


def cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def resolve_device(device: str, cuda_available_func: Any = cuda_available) -> str:
    selected = str(device or "auto").strip().lower()
    if selected == "auto":
        return "0" if cuda_available_func() else "cpu"
    if selected in {"cuda", "cuda:0"}:
        return "0"
    return selected


def realtime_target_frame(base_frame: int, fps: float, elapsed_seconds: float, frame_count: int) -> int:
    target = int(base_frame + max(0.0, elapsed_seconds) * max(0.0, fps))
    if frame_count > 0:
        return min(target, frame_count - 1)
    return max(0, target)


def should_run_ai(frame_index: int, next_ai_frame: int) -> bool:
    return frame_index >= next_ai_frame


def should_realtime_seek(frame_index: int, target_frame: int, threshold_frames: int) -> bool:
    return target_frame - frame_index > max(0, threshold_frames)


def counter_missing_frames(fps: float, realtime: bool) -> int:
    seconds = 8.0 if realtime else 2.0
    return max(1, int(fps * seconds))


def duplicate_suppression_frames(fps: float) -> int:
    return max(1, int(fps * 1.5))


def runtime_diagnostics(
    fps: float,
    ai_frame_count: int,
    elapsed_seconds: float,
    current_lag_frames: int,
    max_lag_frames: int,
    realtime_seek_count: int,
    realtime_skipped_frames: int,
) -> dict[str, float | int]:
    effective_ai_fps = ai_frame_count / elapsed_seconds if elapsed_seconds > 0 else 0.0
    current_lag_sec = current_lag_frames / fps if fps > 0 else 0.0
    max_lag_sec = max_lag_frames / fps if fps > 0 else 0.0
    return {
        "ai_frame_count": int(ai_frame_count),
        "effective_ai_fps": round(effective_ai_fps, 2),
        "current_lag_frames": int(current_lag_frames),
        "current_lag_sec": round(current_lag_sec, 2),
        "max_lag_frames": int(max_lag_frames),
        "max_lag_sec": round(max_lag_sec, 2),
        "realtime_seek_count": int(realtime_seek_count),
        "realtime_skipped_frames": int(realtime_skipped_frames),
    }


def save_uploaded_file(upload_file: Any, destination_dir: Path, extensions: set[str]) -> str:
    original_name = Path(upload_file.filename or "").name
    if not original_name:
        raise ValueError("file name is empty")
    suffix = Path(original_name).suffix.lower()
    if suffix not in extensions:
        allowed = ", ".join(sorted(extensions))
        raise ValueError(f"unsupported file type '{suffix}', expected one of: {allowed}")

    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", original_name)
    destination_dir.mkdir(parents=True, exist_ok=True)
    target = destination_dir / safe_name
    if target.exists():
        target = destination_dir / f"{target.stem}_{int(time.time())}{target.suffix}"

    with target.open("wb") as output:
        shutil.copyfileobj(upload_file.file, output)
    return _relative_posix(ROOT_DIR, target)


@dataclass(frozen=True)
class Detection:
    name: str
    track_id: Optional[int]
    box: Box
    confidence: float


@dataclass
class ManualCounter:
    by_truck: dict[str, int] | None = None

    def __post_init__(self) -> None:
        if self.by_truck is None:
            self.by_truck = {}

    @property
    def total(self) -> int:
        return sum(self.by_truck.values())

    def adjust(self, truck_id: str, delta: int) -> None:
        if not truck_id:
            truck_id = "manual"
        current = self.by_truck.get(truck_id, 0)
        self.by_truck[truck_id] = max(0, current + delta)


def normalize_plate_text(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


class PlateAggregator:
    def __init__(self, min_text_length: int = 4) -> None:
        self._texts_by_truck: dict[str, Counter[str]] = defaultdict(Counter)
        self._confidence_by_truck: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._lock = threading.RLock()
        self.min_text_length = max(1, int(min_text_length))

    def add(self, truck_id: str, text: str, confidence: float = 0.0) -> None:
        normalized = normalize_plate_text(text)
        if len(normalized) < self.min_text_length:
            return
        with self._lock:
            self._texts_by_truck[truck_id][normalized] += 1
            self._confidence_by_truck[truck_id][normalized] += max(0.0, float(confidence))

    def best_by_truck(self) -> dict[str, str]:
        with self._lock:
            result = {}
            for truck_id, counts in self._texts_by_truck.items():
                if counts:
                    confidences = self._confidence_by_truck.get(truck_id, {})
                    result[truck_id] = max(
                        counts,
                        key=lambda text: (
                            counts[text] * 3.0
                            + confidences.get(text, 0.0)
                            + min(len(text), 10) * 0.15
                        ),
                    )
            return result


@dataclass(frozen=True)
class OcrTask:
    truck_id: str
    frame_index: int
    crop: Any


class AsyncOcrWorker:
    def __init__(
        self,
        reader: Optional[Any],
        plates: PlateAggregator,
        min_frame_interval: int,
        max_queue_size: int,
        read_plate_func: Optional[Any] = None,
    ) -> None:
        self.reader = reader
        self.plates = plates
        self.min_frame_interval = max(1, int(min_frame_interval))
        self.queue: queue.Queue[Optional[OcrTask]] = queue.Queue(maxsize=max(1, int(max_queue_size)))
        self.read_plate_func = read_plate_func
        self._last_submitted_frame: dict[str, int] = {}
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self.reader is None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, truck_id: str, frame_index: int, crop: Any) -> bool:
        if not truck_id:
            truck_id = "unknown"
        last_frame = self._last_submitted_frame.get(truck_id)
        if last_frame is not None and frame_index - last_frame < self.min_frame_interval:
            return False
        try:
            self.queue.put_nowait(OcrTask(truck_id, frame_index, crop))
        except queue.Full:
            return False
        self._last_submitted_frame[truck_id] = frame_index
        return True

    def stop(self) -> None:
        if self._thread is None:
            return
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while True:
            task = self.queue.get()
            try:
                if task is None:
                    return
                read_func = self.read_plate_func or read_plate_result
                result = read_func(self.reader, task.crop)
                if isinstance(result, tuple):
                    text, confidence = result
                else:
                    text, confidence = result, 0.0
                if text:
                    self.plates.add(task.truck_id, str(text), confidence=float(confidence))
            finally:
                self.queue.task_done()


def build_truck_rows(
    auto_by_truck: dict[str, int],
    manual_by_truck: dict[str, int],
    plates_by_truck: dict[str, str],
) -> list[dict[str, Any]]:
    truck_ids = sorted(set(auto_by_truck) | set(manual_by_truck) | set(plates_by_truck))
    return [
        {
            "truck_id": truck_id,
            "auto": int(auto_by_truck.get(truck_id, 0)),
            "manual": int(manual_by_truck.get(truck_id, 0)),
            "total": int(auto_by_truck.get(truck_id, 0)) + int(manual_by_truck.get(truck_id, 0)),
            "plate": plates_by_truck.get(truck_id, ""),
        }
        for truck_id in truck_ids
    ]


@dataclass
class TruckTrack:
    truck_id: str
    box: Box
    last_seen_frame: int


class TruckRegistry:
    def __init__(self, max_missing_frames: int) -> None:
        self.max_missing_frames = max_missing_frames
        self._next_id = 1
        self._tracks: dict[str, TruckTrack] = {}

    def update(self, zone_boxes: list[Box], frame_index: int) -> list[tuple[str, Box]]:
        assignments: list[tuple[str, Box]] = []
        used_ids: set[str] = set()

        for box in zone_boxes:
            truck_id = self._match_existing(box, frame_index, used_ids)
            if truck_id is None:
                truck_id = f"truck_{self._next_id}"
                self._next_id += 1
            self._tracks[truck_id] = TruckTrack(truck_id, box, frame_index)
            used_ids.add(truck_id)
            assignments.append((truck_id, box))

        for truck_id, track in list(self._tracks.items()):
            if truck_id in used_ids:
                continue
            if frame_index - track.last_seen_frame <= self.max_missing_frames:
                assignments.append((truck_id, track.box))

        return assignments

    def _match_existing(self, box: Box, frame_index: int, used_ids: set[str]) -> Optional[str]:
        best_id = None
        best_score = 0.0
        for truck_id, track in self._tracks.items():
            if truck_id in used_ids:
                continue
            if frame_index - track.last_seen_frame > self.max_missing_frames:
                continue
            score = box_iou(box, track.box)
            if score <= 0.0 and center_distance(box, track.box) < max(box_width(box), box_height(box), 1) * 0.75:
                score = 0.01
            if score > best_score:
                best_score = score
                best_id = truck_id
        return best_id


@dataclass
class GateCandidate:
    uid: int
    box: Box
    first_seen_frame: int
    last_seen_frame: int
    last_track_id: Optional[int]
    truck_id: str
    min_inside_ratio: float
    max_inside_ratio: float
    counted: bool = False
    ignored_initial_inside: bool = False
    recovered_crossing: bool = False
    inside_streak: int = 0


@dataclass(frozen=True)
class CountEventMemory:
    truck_id: str
    frame_index: int
    box: Box


def box_width(box: Box) -> float:
    return max(0.0, box.x2 - box.x1)


def box_height(box: Box) -> float:
    return max(0.0, box.y2 - box.y1)


def center_distance(first: Box, second: Box) -> float:
    x1, y1 = first.center
    x2, y2 = second.center
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5


def box_iou(first: Box, second: Box) -> float:
    x1 = max(first.x1, second.x1)
    y1 = max(first.y1, second.y1)
    x2 = min(first.x2, second.x2)
    y2 = min(first.y2, second.y2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_first = box_width(first) * box_height(first)
    area_second = box_width(second) * box_height(second)
    union = area_first + area_second - inter
    return inter / union if union > 0 else 0.0


def intersection_ratio(inner: Box, outer: Box) -> float:
    x1 = max(inner.x1, outer.x1)
    y1 = max(inner.y1, outer.y1)
    x2 = min(inner.x2, outer.x2)
    y2 = min(inner.y2, outer.y2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = box_width(inner) * box_height(inner)
    return inter / area if area > 0 else 0.0


def expanded_gate_zone(cargo_box: Box) -> Box:
    width = box_width(cargo_box)
    height = box_height(cargo_box)
    return Box(
        max(0.0, cargo_box.x1 - width * 1.05),
        max(0.0, cargo_box.y1 - height * 0.35),
        cargo_box.x2 + width * 0.25,
        cargo_box.y2 + height * 0.45,
    )


def observation_gate_zone(cargo_box: Box) -> Box:
    width = box_width(cargo_box)
    height = box_height(cargo_box)
    return Box(
        cargo_box.x1 - width * 3.0,
        cargo_box.y1 - height * 0.75,
        cargo_box.x2 + width * 1.0,
        cargo_box.y2 + height * 1.25,
    )


def size_ratio(first: Box, second: Box) -> float:
    first_area = max(1.0, box_width(first) * box_height(first))
    second_area = max(1.0, box_width(second) * box_height(second))
    return min(first_area, second_area) / max(first_area, second_area)


class LoadingGateCounter:
    def __init__(
        self,
        max_missing_frames: int = 40,
        inside_ratio_threshold: float = 0.7,
        outside_ratio_threshold: float = 0.2,
        duplicate_suppression_frames: int = 45,
        required_inside_observations: int = 2,
    ) -> None:
        self.max_missing_frames = max_missing_frames
        self.inside_ratio_threshold = inside_ratio_threshold
        self.outside_ratio_threshold = outside_ratio_threshold
        self.duplicate_suppression_frames = max(0, duplicate_suppression_frames)
        self.required_inside_observations = max(1, required_inside_observations)
        self.counts_by_zone: dict[str, int] = {}
        self._next_uid = 1
        self._candidates: dict[int, GateCandidate] = {}
        self._recent_count_events: list[CountEventMemory] = []

    def update(
        self,
        detections: list[Detection],
        zones: list[tuple[str, Box]],
        frame_index: int,
    ) -> Optional[dict[str, Any]]:
        for truck_id, _ in zones:
            self.counts_by_zone.setdefault(truck_id, 0)

        if not zones:
            return None

        events = []
        used_candidate_ids: set[int] = set()
        fridge_detections = [detection for detection in detections if detection.name == CLASS_FRIDGE]

        for detection in fridge_detections:
            zone_match = self._find_zone_for_detection(detection, zones)
            if zone_match is None:
                continue
            truck_id, cargo_box, inside_ratio = zone_match
            candidate = self._match_candidate(detection, truck_id, cargo_box, frame_index, used_candidate_ids)
            if candidate is None:
                candidate = self._new_candidate(detection, truck_id, inside_ratio, frame_index)
            else:
                candidate.box = detection.box
                candidate.last_seen_frame = frame_index
                candidate.last_track_id = detection.track_id
                candidate.min_inside_ratio = min(candidate.min_inside_ratio, inside_ratio)
                candidate.max_inside_ratio = max(candidate.max_inside_ratio, inside_ratio)
                candidate.truck_id = truck_id
            used_candidate_ids.add(candidate.uid)

            if self._should_count(candidate, inside_ratio):
                if self._is_recent_duplicate_count(candidate, frame_index):
                    candidate.ignored_initial_inside = True
                    continue
                candidate.counted = True
                self.counts_by_zone[truck_id] = self.counts_by_zone.get(truck_id, 0) + 1
                self._recent_count_events.append(CountEventMemory(truck_id, frame_index, detection.box))
                events.append(
                    {
                        "frame_index": frame_index,
                        "track_id": detection.track_id,
                        "box_uid": candidate.uid,
                        "truck_id": truck_id,
                        "inside_ratio": round(inside_ratio, 3),
                        "confidence": round(detection.confidence, 3),
                    }
                )

        self._expire_old_candidates(frame_index)
        self._expire_recent_count_events(frame_index)
        return events[0] if events else None

    def _find_zone_for_detection(
        self,
        detection: Detection,
        zones: list[tuple[str, Box]],
    ) -> Optional[tuple[str, Box, float]]:
        best: Optional[tuple[str, Box, float]] = None
        best_ratio = 0.0
        for truck_id, cargo_box in zones:
            gate = expanded_gate_zone(cargo_box)
            observation_gate = observation_gate_zone(cargo_box)
            inside_ratio = intersection_ratio(detection.box, cargo_box)
            if (
                not gate.contains_center_of(detection.box)
                and not observation_gate.contains_center_of(detection.box)
                and inside_ratio <= 0.0
            ):
                continue
            if inside_ratio >= best_ratio:
                best = (truck_id, cargo_box, inside_ratio)
                best_ratio = inside_ratio
        return best

    def _match_candidate(
        self,
        detection: Detection,
        truck_id: str,
        cargo_box: Box,
        frame_index: int,
        used_candidate_ids: set[int],
    ) -> Optional[GateCandidate]:
        if detection.track_id is not None:
            for candidate in self._candidates.values():
                if candidate.uid in used_candidate_ids:
                    continue
                if candidate.truck_id == truck_id and candidate.last_track_id == detection.track_id:
                    if frame_index - candidate.last_seen_frame <= self.max_missing_frames:
                        return candidate

        gate = expanded_gate_zone(cargo_box)
        gate_diag = max(1.0, (box_width(gate) ** 2 + box_height(gate) ** 2) ** 0.5)
        matches: list[tuple[float, GateCandidate]] = []
        for candidate in self._candidates.values():
            if candidate.uid in used_candidate_ids or candidate.truck_id != truck_id or candidate.counted:
                continue
            missing = frame_index - candidate.last_seen_frame
            if missing < 0 or missing > self.max_missing_frames:
                continue
            if size_ratio(detection.box, candidate.box) < 0.35:
                continue
            iou = box_iou(detection.box, candidate.box)
            distance = center_distance(detection.box, candidate.box)
            if iou <= 0.0 and distance > gate_diag * 0.42:
                continue
            score = iou + max(0.0, 1.0 - distance / gate_diag) * 0.25
            matches.append((score, candidate))

        matches.sort(key=lambda item: item[0], reverse=True)
        if not matches:
            return self._match_crossing_fallback(detection, truck_id, cargo_box, frame_index, used_candidate_ids)
        if len(matches) > 1 and matches[1][0] >= matches[0][0] * 0.72:
            return None
        return matches[0][1]

    def _match_crossing_fallback(
        self,
        detection: Detection,
        truck_id: str,
        cargo_box: Box,
        frame_index: int,
        used_candidate_ids: set[int],
    ) -> Optional[GateCandidate]:
        current_inside = intersection_ratio(detection.box, cargo_box)
        if current_inside < self.outside_ratio_threshold:
            return None

        gate = observation_gate_zone(cargo_box)
        gate_diag = max(1.0, (box_width(gate) ** 2 + box_height(gate) ** 2) ** 0.5)
        detection_center_x, detection_center_y = detection.box.center
        cargo_center_x, cargo_center_y = cargo_box.center
        matches: list[tuple[float, GateCandidate]] = []
        fallback_missing_frames = self.max_missing_frames * 3
        partial_recovery_threshold = max(self.outside_ratio_threshold, self.inside_ratio_threshold * 0.75)

        for candidate in self._candidates.values():
            if candidate.uid in used_candidate_ids or candidate.truck_id != truck_id:
                continue
            if candidate.counted or candidate.ignored_initial_inside:
                continue
            missing = frame_index - candidate.last_seen_frame
            if missing < 0 or missing > fallback_missing_frames:
                continue
            if candidate.min_inside_ratio > partial_recovery_threshold:
                continue
            if candidate.max_inside_ratio <= 0.0 or candidate.max_inside_ratio >= self.inside_ratio_threshold:
                continue
            if size_ratio(detection.box, candidate.box) < 0.18:
                continue

            candidate_center_x, candidate_center_y = candidate.box.center
            moved_toward_cargo_x = abs(detection_center_x - cargo_center_x) <= abs(candidate_center_x - cargo_center_x)
            moved_toward_cargo_y = abs(detection_center_y - cargo_center_y) <= abs(candidate_center_y - cargo_center_y) + box_height(cargo_box)
            if not moved_toward_cargo_x and not moved_toward_cargo_y:
                continue

            distance = center_distance(detection.box, candidate.box)
            if distance > gate_diag * 0.75:
                continue
            recency = max(0.0, 1.0 - missing / max(1.0, self.max_missing_frames))
            score = current_inside + candidate.max_inside_ratio + recency * 0.25 - distance / gate_diag * 0.1
            matches.append((score, candidate))

        matches.sort(key=lambda item: item[0], reverse=True)
        if not matches:
            return None
        if len(matches) > 1 and matches[1][0] >= matches[0][0] * 0.85:
            return None
        matches[0][1].recovered_crossing = True
        return matches[0][1]

    def _new_candidate(
        self,
        detection: Detection,
        truck_id: str,
        inside_ratio: float,
        frame_index: int,
    ) -> GateCandidate:
        candidate = GateCandidate(
            uid=self._next_uid,
            box=detection.box,
            first_seen_frame=frame_index,
            last_seen_frame=frame_index,
            last_track_id=detection.track_id,
            truck_id=truck_id,
            min_inside_ratio=inside_ratio,
            max_inside_ratio=inside_ratio,
            ignored_initial_inside=inside_ratio >= self.inside_ratio_threshold,
            inside_streak=1 if inside_ratio >= self.inside_ratio_threshold else 0,
        )
        self._next_uid += 1
        self._candidates[candidate.uid] = candidate
        return candidate

    def _should_count(self, candidate: GateCandidate, inside_ratio: float) -> bool:
        if candidate.counted or candidate.ignored_initial_inside:
            return False
        if inside_ratio >= self.inside_ratio_threshold:
            candidate.inside_streak += 1
        else:
            candidate.inside_streak = 0
        partial_start_threshold = max(self.outside_ratio_threshold, self.inside_ratio_threshold * 0.75)
        return (
            inside_ratio >= self.inside_ratio_threshold
            and candidate.inside_streak >= self.required_inside_observations
            and (
                candidate.min_inside_ratio <= self.outside_ratio_threshold
                or candidate.min_inside_ratio <= partial_start_threshold
                or candidate.recovered_crossing
            )
        )

    def _is_recent_duplicate_count(self, candidate: GateCandidate, frame_index: int) -> bool:
        for event in self._recent_count_events:
            if event.truck_id != candidate.truck_id:
                continue
            frame_delta = frame_index - event.frame_index
            if frame_delta < 0 or frame_delta > self.duplicate_suppression_frames:
                continue
            if box_iou(candidate.box, event.box) >= 0.2:
                return True
            distance = center_distance(candidate.box, event.box)
            size = max(
                box_width(candidate.box),
                box_height(candidate.box),
                box_width(event.box),
                box_height(event.box),
                1.0,
            )
            if distance <= size * 1.25:
                return True
        return False

    def _expire_old_candidates(self, frame_index: int) -> None:
        for uid, candidate in list(self._candidates.items()):
            if frame_index - candidate.last_seen_frame > self.max_missing_frames * 3:
                del self._candidates[uid]

    def _expire_recent_count_events(self, frame_index: int) -> None:
        self._recent_count_events = [
            event
            for event in self._recent_count_events
            if frame_index - event.frame_index <= self.duplicate_suppression_frames
        ]

    def active_candidates(self) -> list[dict[str, Any]]:
        return [
            {
                "uid": candidate.uid,
                "track_id": candidate.last_track_id,
                "truck_id": candidate.truck_id,
                "first_seen_frame": candidate.first_seen_frame,
                "last_seen_frame": candidate.last_seen_frame,
                "min_inside_ratio": round(candidate.min_inside_ratio, 3),
                "max_inside_ratio": round(candidate.max_inside_ratio, 3),
                "counted": candidate.counted,
                "ignored_initial_inside": candidate.ignored_initial_inside,
                "recovered_crossing": candidate.recovered_crossing,
            }
            for candidate in sorted(self._candidates.values(), key=lambda item: item.uid)
        ]


def apply_roi_filter(detections: list[Detection], roi: Optional[Box]) -> list[Detection]:
    if roi is None:
        return detections
    return [detection for detection in detections if roi.contains_center_of(detection.box)]


def result_detections(result: Any) -> list[Detection]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    class_ids = boxes.cls.cpu().numpy().astype(int)
    confidences = boxes.conf.cpu().numpy()
    xyxy = boxes.xyxy.cpu().numpy()
    if boxes.id is None:
        track_ids: list[Optional[int]] = [None] * len(class_ids)
    else:
        track_ids = [int(value) for value in boxes.id.cpu().numpy().astype(int)]

    detections = []
    for class_id, track_id, coords, confidence in zip(class_ids, track_ids, xyxy, confidences):
        detections.append(
            Detection(
                name=result.names[int(class_id)],
                track_id=track_id,
                box=Box(float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])),
                confidence=float(confidence),
            )
        )
    return detections


def safe_crop(image: Any, box: Box, margin_ratio: float = 0.15) -> Any:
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


def plate_crop_variants(crop: Any) -> list[Any]:
    if crop is None:
        return []
    try:
        import cv2
        import numpy as np
    except ImportError:
        return [crop]

    height, width = crop.shape[:2]
    if height <= 0 or width <= 0:
        return []
    variants = []
    for scale in {4.0, 8.0, max(3.0, 160.0 / max(1, width), 80.0 / max(1, height))}:
        resized_color = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        for angle in (-10, -5, 0, 5, 10):
            h, w = resized_color.shape[:2]
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            rotated = cv2.warpAffine(
                resized_color,
                matrix,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            variants.append(rotated)

    resized = variants[0]
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if len(resized.shape) == 3 else resized
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(clahe, -1, sharpen_kernel)
    threshold = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        7,
    )
    inverted = cv2.bitwise_not(threshold)
    return variants + [clahe, sharpened, threshold, inverted]


def load_ocr_reader(enabled: bool, use_gpu: bool) -> tuple[Optional[Any], str]:
    if not enabled:
        return None, "off"
    try:
        import easyocr
    except ImportError:
        return None, "unavailable: easyocr is not installed"
    return easyocr.Reader(["en"], gpu=use_gpu), "ready"


def read_plate_result(reader: Optional[Any], crop: Any) -> tuple[str, float]:
    if reader is None or crop is None:
        return "", 0.0
    best_text = ""
    best_score = -1.0
    for variant in plate_crop_variants(crop):
        for allowlist in ("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", None):
            kwargs = {}
            if allowlist is not None:
                kwargs["allowlist"] = allowlist
            results = reader.readtext(
                variant,
                detail=1,
                paragraph=False,
                **kwargs,
            )
            parts = []
            scores = []
            for result in results:
                text = str(result[1]).strip()
                if not text:
                    continue
                parts.append(text)
                if len(result) > 2:
                    scores.append(float(result[2]))
            normalized = normalize_plate_text("".join(parts))
            if not normalized:
                continue
            score = sum(scores) / len(scores) if scores else 0.0
            if score > best_score:
                best_text = normalized
                best_score = score
    return best_text, max(0.0, best_score)


def read_plate_text(reader: Optional[Any], crop: Any) -> str:
    return read_plate_result(reader, crop)[0]


def read_plate_text_fast(reader: Optional[Any], crop: Any) -> str:
    return read_plate_text(reader, crop)


def nearest_truck_id(box: Box, zones: list[tuple[str, Box]]) -> str:
    if not zones:
        return "truck_1"
    box_center = Box(box.center[0], box.center[1], box.center[0], box.center[1])
    best_id = zones[0][0]
    best_distance = float("inf")
    for truck_id, zone_box in zones:
        distance = center_distance(box_center, zone_box)
        if distance < best_distance:
            best_distance = distance
            best_id = truck_id
    return best_id


class UidCandidateLogger:
    fieldnames = [
        "frame_index",
        "uid",
        "track_id",
        "truck_id",
        "first_seen_frame",
        "last_seen_frame",
        "min_inside_ratio",
        "max_inside_ratio",
        "counted",
        "ignored_initial_inside",
        "recovered_crossing",
    ]

    def __init__(self, path: Path) -> None:
        self.path = path
        self._last_frame: Optional[int] = None
        self.last_error: Optional[str] = None

    def reset(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.fieldnames)
                writer.writeheader()
            self.last_error = None
        except OSError as exc:
            self.last_error = str(exc)
        finally:
            self._last_frame = None

    def log(self, frame_index: int, candidates: list[dict[str, Any]]) -> None:
        if self._last_frame == frame_index:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_header = not self.path.exists() or self.path.stat().st_size == 0
            with self.path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.fieldnames, extrasaction="ignore")
                if write_header:
                    writer.writeheader()
                for candidate in candidates:
                    row = {name: candidate.get(name, "") for name in self.fieldnames}
                    row["frame_index"] = frame_index
                    writer.writerow(row)
            self.last_error = None
        except OSError as exc:
            self.last_error = str(exc)
        finally:
            self._last_frame = frame_index


class LiveProcessor:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.worker: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.seek_request: Optional[int] = None
        self.roi_norm: Optional[dict[str, float]] = None
        self.manual = ManualCounter()
        self.plates = PlateAggregator()
        self.latest_jpeg: Optional[bytes] = None
        self.state: dict[str, Any] = self._initial_state()

    def _initial_state(self) -> dict[str, Any]:
        return {
            "running": False,
            "paused": False,
            "status": "idle",
            "video": None,
            "model": str(DEFAULT_MODEL),
            "frame_index": 0,
            "frame_count": 0,
            "fps": 0.0,
            "time_sec": 0.0,
            "auto_total": 0,
            "manual_total": 0,
            "total": 0,
            "auto_by_truck": {},
            "manual_by_truck": {},
            "total_by_truck": {},
            "plates_by_truck": {},
            "truck_rows": [],
            "ocr_enabled": False,
            "ocr_status": "off",
            "ocr_interval": 30,
            "ocr_queue_size": 8,
            "realtime": False,
            "ai_fps": 8.0,
            "ai_frame_count": 0,
            "effective_ai_fps": 0.0,
            "current_lag_frames": 0,
            "current_lag_sec": 0.0,
            "max_lag_frames": 0,
            "max_lag_sec": 0.0,
            "realtime_seek_count": 0,
            "realtime_skipped_frames": 0,
            "imgsz": 960,
            "events": [],
            "detections": [],
            "trucks": [],
            "candidates": [],
            "candidate_log": str(UID_CANDIDATE_LOG),
            "candidate_log_error": None,
            "error": None,
            "roi": None,
        }

    def available_videos(self) -> list[str]:
        return discover_videos(ROOT_DIR)

    def available_models(self) -> list[str]:
        return discover_models(ROOT_DIR)

    def start(self, config: dict[str, Any]) -> None:
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise RuntimeError("processing is already running")
            self.stop_event.clear()
            self.pause_event.clear()
            self.seek_request = None
            self.manual = ManualCounter()
            self.plates = PlateAggregator()
            self.latest_jpeg = None
            self.state = self._initial_state()
            self.state.update(
                {
                    "running": True,
                    "status": "starting",
                    "video": config.get("video"),
                    "model": config.get("model") or str(DEFAULT_MODEL),
                }
            )
            self.worker = threading.Thread(target=self._run, args=(dict(config),), daemon=True)
            self.worker.start()

    def stop(self) -> None:
        self.stop_event.set()
        with self.lock:
            self.state["running"] = False
            self.state["status"] = "stopping"

    def pause(self, paused: bool) -> None:
        if paused:
            self.pause_event.set()
        else:
            self.pause_event.clear()
        with self.lock:
            self.state["paused"] = paused

    def seek(self, frame_index: int) -> None:
        with self.lock:
            self.seek_request = max(0, int(frame_index))

    def set_roi(self, roi: Optional[dict[str, float]]) -> None:
        with self.lock:
            self.roi_norm = roi
            self.state["roi"] = roi

    def adjust(self, truck_id: str, delta: int) -> None:
        with self.lock:
            self.manual.adjust(truck_id, delta)
            self._refresh_totals_locked()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self.state))

    def frame(self) -> Optional[bytes]:
        with self.lock:
            return self.latest_jpeg

    def _run(self, config: dict[str, Any]) -> None:
        try:
            import cv2
            from ultralytics import YOLO

            video_path = ROOT_DIR / str(config.get("video") or "")
            model_path = Path(str(config.get("model") or DEFAULT_MODEL))
            if not model_path.is_absolute():
                model_path = ROOT_DIR / model_path
            if not video_path.exists():
                raise FileNotFoundError(f"video not found: {video_path}")
            if not model_path.exists():
                raise FileNotFoundError(f"model not found: {model_path}")

            conf = float(config.get("conf", 0.25))
            imgsz = int(config.get("imgsz", 960))
            stride = max(1, int(config.get("stride", 5)))
            realtime = bool(config.get("realtime", False))
            ai_fps = max(0.1, float(config.get("ai_fps", 8.0)))
            device = resolve_device(str(config.get("device", "auto")))
            ocr_enabled = bool(config.get("ocr_enabled", False))
            ocr_interval = max(1, int(config.get("ocr_interval", 30)))
            ocr_queue_size = max(1, int(config.get("ocr_queue_size", 8)))

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise RuntimeError(f"cannot open video: {video_path}")

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            truck_registry = TruckRegistry(max_missing_frames=int(fps * 120))
            counter = LoadingGateCounter(
                max_missing_frames=counter_missing_frames(fps, realtime),
                inside_ratio_threshold=0.7,
                duplicate_suppression_frames=duplicate_suppression_frames(fps),
            )
            model = YOLO(str(model_path))
            ocr_reader, ocr_status = load_ocr_reader(ocr_enabled, use_gpu=device != "cpu")
            ocr_worker = AsyncOcrWorker(
                reader=ocr_reader,
                plates=self.plates,
                min_frame_interval=ocr_interval,
                max_queue_size=ocr_queue_size,
            )
            ocr_worker.start()
            events: list[dict[str, Any]] = []
            candidate_logger = UidCandidateLogger(UID_CANDIDATE_LOG)
            candidate_logger.reset()

            with self.lock:
                self.state.update(
                    {
                        "status": "running",
                        "fps": fps,
                        "frame_count": frame_count,
                        "ocr_enabled": ocr_enabled,
                        "ocr_status": ocr_status,
                        "ocr_interval": ocr_interval,
                        "ocr_queue_size": ocr_queue_size,
                        "realtime": realtime,
                        "ai_fps": ai_fps,
                        "imgsz": imgsz,
                        **runtime_diagnostics(fps, 0, 0.0, 0, 0, 0, 0),
                        "candidate_log": str(UID_CANDIDATE_LOG),
                        "candidate_log_error": candidate_logger.last_error,
                    }
                )

            frame_index = 0
            realtime_base_frame = 0
            realtime_start = time.perf_counter()
            ai_frame_interval = max(1, int(round(fps / ai_fps))) if realtime else stride
            realtime_seek_threshold = max(ai_frame_interval, int(round(fps))) if realtime else 0
            next_ai_frame = 0
            ai_frame_count = 0
            realtime_seek_count = 0
            realtime_skipped_frames = 0
            current_lag_frames = 0
            max_lag_frames = 0
            latest_detections: list[Detection] = []
            latest_zones: list[tuple[str, Box]] = []
            latest_roi: Optional[Box] = None
            while not self.stop_event.is_set():
                with self.lock:
                    seek_to = self.seek_request
                    self.seek_request = None
                if seek_to is not None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, seek_to)
                    frame_index = seek_to
                    truck_registry = TruckRegistry(max_missing_frames=int(fps * 120))
                    counter = LoadingGateCounter(
                        max_missing_frames=counter_missing_frames(fps, realtime),
                        inside_ratio_threshold=0.7,
                        duplicate_suppression_frames=duplicate_suppression_frames(fps),
                    )
                    self.plates = PlateAggregator()
                    ocr_worker.plates = self.plates
                    events = []
                    candidate_logger.reset()
                    realtime_base_frame = seek_to
                    realtime_start = time.perf_counter()
                    next_ai_frame = seek_to
                    ai_frame_count = 0
                    realtime_seek_count = 0
                    realtime_skipped_frames = 0
                    current_lag_frames = 0
                    max_lag_frames = 0
                    latest_detections = []
                    latest_zones = []
                    latest_roi = None

                if seek_to is None:
                    while self.pause_event.is_set() and not self.stop_event.is_set():
                        time.sleep(0.1)
                        if realtime:
                            realtime_start = time.perf_counter() - (
                                (frame_index - realtime_base_frame) / fps if fps else 0
                            )
                        with self.lock:
                            seek_to = self.seek_request
                            self.seek_request = None
                        if seek_to is not None:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, seek_to)
                            frame_index = seek_to
                            truck_registry = TruckRegistry(max_missing_frames=int(fps * 120))
                            counter = LoadingGateCounter(
                                max_missing_frames=counter_missing_frames(fps, realtime),
                                inside_ratio_threshold=0.7,
                                duplicate_suppression_frames=duplicate_suppression_frames(fps),
                            )
                            self.plates = PlateAggregator()
                            ocr_worker.plates = self.plates
                            events = []
                            candidate_logger.reset()
                            realtime_base_frame = seek_to
                            realtime_start = time.perf_counter()
                            next_ai_frame = seek_to
                            ai_frame_count = 0
                            realtime_seek_count = 0
                            realtime_skipped_frames = 0
                            current_lag_frames = 0
                            max_lag_frames = 0
                            latest_detections = []
                            latest_zones = []
                            latest_roi = None
                            break

                if realtime and seek_to is None:
                    target_frame = realtime_target_frame(
                        base_frame=realtime_base_frame,
                        fps=fps,
                        elapsed_seconds=time.perf_counter() - realtime_start,
                        frame_count=frame_count,
                    )
                    if target_frame <= frame_index:
                        current_lag_frames = 0
                        time.sleep(0.005)
                        continue
                    current_lag_frames = max(0, target_frame - frame_index)
                    max_lag_frames = max(max_lag_frames, current_lag_frames)
                    if should_realtime_seek(frame_index, target_frame, realtime_seek_threshold):
                        skipped = max(0, target_frame - frame_index)
                        realtime_seek_count += 1
                        realtime_skipped_frames += skipped
                        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                        current_lag_frames = 0
                elif not realtime:
                    current_lag_frames = 0

                ok, frame = cap.read()
                if not ok:
                    break
                frame_index = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                if not realtime and frame_index % stride != 0:
                    continue

                run_ai = should_run_ai(frame_index, next_ai_frame)
                if run_ai:
                    ai_frame_count += 1
                    result = model.track(
                        source=frame,
                        persist=True,
                        tracker="botsort.yaml",
                        imgsz=imgsz,
                        conf=conf,
                        iou=0.7,
                        device=device,
                        verbose=False,
                    )[0]
                    detections = result_detections(result)
                    roi = self._pixel_roi(frame.shape[1], frame.shape[0])
                    detections = apply_roi_filter(detections, roi)
                    zone_boxes = [detection.box for detection in detections if detection.name == CLASS_ZONE]
                    zones = truck_registry.update(zone_boxes, frame_index)

                    event = counter.update(detections, zones, frame_index)
                    candidate_snapshot = counter.active_candidates()
                    candidate_logger.log(frame_index, candidate_snapshot)
                    if event is not None:
                        row = {
                            "frame_index": frame_index,
                            "time_sec": frame_index / fps if fps else 0,
                            "track_id": event["track_id"],
                            "box_uid": event["box_uid"],
                            "truck_id": event["truck_id"],
                            "inside_ratio": event["inside_ratio"],
                            "confidence": event["confidence"],
                        }
                        events.append(row)

                    if ocr_reader is not None:
                        for detection in detections:
                            if detection.name != CLASS_PLATE:
                                continue
                            crop = safe_crop(result.orig_img, detection.box, margin_ratio=0.2)
                            ocr_worker.submit(nearest_truck_id(detection.box, zones), frame_index, crop)

                    latest_detections = detections
                    latest_zones = zones
                    latest_roi = roi
                    next_ai_frame = frame_index + ai_frame_interval
                else:
                    detections = latest_detections
                    zones = latest_zones
                    roi = latest_roi
                    candidate_snapshot = counter.active_candidates()

                annotated = self._draw_frame(cv2, frame, detections, zones, counter.counts_by_zone, roi)
                ok_jpg, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok_jpg:
                    with self.lock:
                        self.latest_jpeg = encoded.tobytes()
                        self.state.update(
                            {
                                "frame_index": frame_index,
                                "time_sec": frame_index / fps if fps else 0,
                                "auto_total": len(events),
                                "auto_by_truck": dict(counter.counts_by_zone),
                                "events": list(events[-100:]),
                                "detections": [self._detection_json(item) for item in detections],
                                "trucks": [{"truck_id": truck_id, "box": asdict(box)} for truck_id, box in zones],
                                "candidates": candidate_snapshot,
                                **runtime_diagnostics(
                                    fps=fps,
                                    ai_frame_count=ai_frame_count,
                                    elapsed_seconds=max(0.0, time.perf_counter() - realtime_start),
                                    current_lag_frames=current_lag_frames,
                                    max_lag_frames=max_lag_frames,
                                    realtime_seek_count=realtime_seek_count,
                                    realtime_skipped_frames=realtime_skipped_frames,
                                ),
                                "candidate_log_error": candidate_logger.last_error,
                            }
                        )
                        self._refresh_totals_locked()

            ocr_worker.stop()
            cap.release()
            with self.lock:
                self.state["running"] = False
                self.state["status"] = "stopped" if self.stop_event.is_set() else "finished"
        except Exception as exc:
            with self.lock:
                self.state["running"] = False
                self.state["status"] = "error"
                self.state["error"] = str(exc)

    def _pixel_roi(self, width: int, height: int) -> Optional[Box]:
        with self.lock:
            roi = self.roi_norm
        if roi is None:
            return None
        return Box(
            float(roi["x"] * width),
            float(roi["y"] * height),
            float((roi["x"] + roi["w"]) * width),
            float((roi["y"] + roi["h"]) * height),
        )

    def _refresh_totals_locked(self) -> None:
        auto_by_truck = dict(self.state.get("auto_by_truck", {}))
        manual_by_truck = dict(self.manual.by_truck or {})
        plates_by_truck = self.plates.best_by_truck()
        truck_ids = sorted(set(auto_by_truck) | set(manual_by_truck))
        total_by_truck = {
            truck_id: int(auto_by_truck.get(truck_id, 0)) + int(manual_by_truck.get(truck_id, 0))
            for truck_id in truck_ids
        }
        self.state["manual_total"] = self.manual.total
        self.state["manual_by_truck"] = manual_by_truck
        self.state["plates_by_truck"] = plates_by_truck
        self.state["total_by_truck"] = total_by_truck
        self.state["truck_rows"] = build_truck_rows(auto_by_truck, manual_by_truck, plates_by_truck)
        self.state["total"] = int(self.state.get("auto_total", 0)) + self.manual.total

    @staticmethod
    def _detection_json(detection: Detection) -> dict[str, Any]:
        return {
            "name": detection.name,
            "track_id": detection.track_id,
            "confidence": round(detection.confidence, 3),
            "box": asdict(detection.box),
        }

    @staticmethod
    def _draw_frame(cv2: Any, frame: Any, detections: list[Detection], zones: list[tuple[str, Box]], counts: dict[str, int], roi: Optional[Box]) -> Any:
        image = frame.copy()
        for truck_id, box in zones:
            draw_box(cv2, image, box, (0, 220, 255), f"{truck_id} count={counts.get(truck_id, 0)}", 3)
        for detection in detections:
            if detection.name == CLASS_FRIDGE:
                label = f"box id={detection.track_id} {detection.confidence:.2f}"
                draw_box(cv2, image, detection.box, (60, 220, 60), label, 2)
            elif detection.name == CLASS_PLATE:
                draw_box(cv2, image, detection.box, (255, 0, 255), f"plate {detection.confidence:.2f}", 2)
        if roi is not None:
            draw_box(cv2, image, roi, (255, 255, 255), "ROI", 2)
        return image


def draw_box(cv2: Any, image: Any, box: Box, color: tuple[int, int, int], label: str, thickness: int) -> None:
    p1 = (int(box.x1), int(box.y1))
    p2 = (int(box.x2), int(box.y2))
    cv2.rectangle(image, p1, p2, color, thickness)
    cv2.putText(image, label, (p1[0], max(22, p1[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


processor = LiveProcessor()


try:
    from fastapi import FastAPI, File, HTTPException, Response, UploadFile
    from fastapi.responses import HTMLResponse, JSONResponse
    from pydantic import BaseModel
except ImportError:
    FastAPI = None
    File = None
    HTTPException = None
    Response = None
    UploadFile = None
    HTMLResponse = None
    JSONResponse = None
    BaseModel = object


if FastAPI is not None:
    app = FastAPI(title="Loading counter")

    class StartRequest(BaseModel):
        video: str
        model: str = str(DEFAULT_MODEL)
        conf: float = 0.25
        imgsz: int = 960
        stride: int = 5
        realtime: bool = False
        ai_fps: float = 8.0
        device: str = "auto"
        ocr_enabled: bool = False
        ocr_interval: int = 30
        ocr_queue_size: int = 8

    class AdjustRequest(BaseModel):
        truck_id: str = "manual"
        delta: int

    class PauseRequest(BaseModel):
        paused: bool

    class SeekRequest(BaseModel):
        frame_index: int

    class RoiRequest(BaseModel):
        roi: Optional[dict[str, float]] = None

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return HTML

    @app.get("/api/config")
    def config() -> dict[str, Any]:
        return {
            "videos": processor.available_videos(),
            "models": processor.available_models(),
            "default_model": _relative_posix(ROOT_DIR, DEFAULT_MODEL) if DEFAULT_MODEL.exists() else str(DEFAULT_MODEL),
            "model_exists": DEFAULT_MODEL.exists(),
        }

    @app.post("/api/upload-video")
    def upload_video(file: UploadFile = File(...)) -> dict[str, str]:
        try:
            path = save_uploaded_file(file, ROOT_DIR / "selected_videos", VIDEO_EXTENSIONS)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"path": path}

    @app.post("/api/upload-model")
    def upload_model(file: UploadFile = File(...)) -> dict[str, str]:
        try:
            path = save_uploaded_file(file, ROOT_DIR / "selected_models", MODEL_EXTENSIONS)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"path": path}

    @app.post("/api/start")
    def start(request: StartRequest) -> dict[str, Any]:
        try:
            processor.start(request.model_dump())
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True}

    @app.post("/api/stop")
    def stop() -> dict[str, Any]:
        processor.stop()
        return {"ok": True}

    @app.post("/api/pause")
    def pause(request: PauseRequest) -> dict[str, Any]:
        processor.pause(request.paused)
        return {"ok": True}

    @app.post("/api/seek")
    def seek(request: SeekRequest) -> dict[str, Any]:
        processor.seek(request.frame_index)
        return {"ok": True}

    @app.post("/api/adjust")
    def adjust(request: AdjustRequest) -> dict[str, Any]:
        processor.adjust(request.truck_id, request.delta)
        return {"ok": True}

    @app.post("/api/roi")
    def set_roi(request: RoiRequest) -> dict[str, Any]:
        processor.set_roi(request.roi)
        return {"ok": True}

    @app.get("/api/state")
    def state() -> JSONResponse:
        return JSONResponse(processor.snapshot())

    @app.get("/frame.jpg")
    def frame() -> Response:
        data = processor.frame()
        if data is None:
            raise HTTPException(status_code=404, detail="no frame yet")
        return Response(content=data, media_type="image/jpeg")


HTML = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Loading counter</title>
  <style>
    :root { color-scheme: dark; font-family: Segoe UI, Arial, sans-serif; }
    body { margin: 0; background: #101214; color: #e9eef2; }
    header { display: flex; align-items: center; justify-content: space-between; padding: 12px 18px; border-bottom: 1px solid #2a3036; background: #15191d; }
    h1 { margin: 0; font-size: 18px; font-weight: 650; }
    main { display: grid; grid-template-columns: minmax(0, 1fr) 360px; gap: 14px; padding: 14px; }
    .video-wrap { position: relative; background: #070809; min-height: 520px; border: 1px solid #2a3036; overflow: hidden; }
    #frame { width: 100%; height: 100%; object-fit: contain; display: block; min-height: 520px; }
    #roiBox { position: absolute; border: 2px solid #ffffff; background: rgba(255,255,255,.08); pointer-events: none; display: none; }
    aside { display: flex; flex-direction: column; gap: 10px; }
    section { border: 1px solid #2a3036; padding: 12px; background: #15191d; border-radius: 7px; }
    label { display: block; font-size: 12px; color: #9facb8; margin-bottom: 5px; }
    input, select, button { box-sizing: border-box; width: 100%; border: 1px solid #38424c; background: #0d1013; color: #e9eef2; padding: 9px 10px; border-radius: 6px; }
    button { cursor: pointer; font-weight: 700; min-height: 38px; transition: background .12s ease, border-color .12s ease, transform .04s ease; }
    button:active { transform: translateY(1px); }
    .btn-start { background: #17663b; border-color: #23824d; }
    .btn-start:hover { background: #1d7a48; }
    .btn-stop { background: #7a2222; border-color: #963030; }
    .btn-stop:hover { background: #933030; }
    .btn-pause { background: #6a5720; border-color: #8a7330; }
    .btn-pause:hover { background: #7f6828; }
    .btn-resume, .btn-roi { background: #1f4f7a; border-color: #2d689b; }
    .btn-resume:hover, .btn-roi:hover { background: #286191; }
    .btn-plus { background: #17663b; border-color: #23824d; font-size: 16px; }
    .btn-plus:hover { background: #1d7a48; }
    .btn-minus { background: #7a2222; border-color: #963030; font-size: 16px; }
    .btn-minus:hover { background: #933030; }
    .btn-neutral { background: #273440; border-color: #40505d; }
    .btn-neutral:hover { background: #32424f; }
    .btn-clear { background: #4b3438; border-color: #6a454b; }
    .btn-clear:hover { background: #5d3f45; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }
    .grid:first-child { margin-top: 0; }
    .row { display: grid; grid-template-columns: 1fr 90px 90px; gap: 10px; align-items: end; }
    .field { margin-top: 10px; }
    .action-block { margin-top: 12px; }
    .metric { display: grid; grid-template-columns: 1fr auto; gap: 8px; font-size: 14px; padding: 4px 0; }
    .toggle { display: flex; align-items: center; gap: 8px; margin-top: 10px; color: #c8d2dc; font-size: 13px; }
    .toggle input { width: auto; }
    .truck-table { display: grid; gap: 6px; margin-top: 10px; font-size: 13px; }
    .truck-row { display: grid; grid-template-columns: 1fr 44px 54px 54px 86px; gap: 8px; align-items: center; padding: 7px 0; border-top: 1px solid #26303a; }
    .truck-head { color: #9facb8; font-size: 11px; text-transform: uppercase; letter-spacing: .04em; border-top: 0; padding-top: 0; }
    .plate { color: #f0d77b; font-weight: 750; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .big { font-size: 44px; font-weight: 750; line-height: 1; }
    .events { max-height: 220px; overflow: auto; font-size: 12px; color: #c8d2dc; }
    .candidate-table { display: grid; gap: 4px; margin-top: 8px; font-size: 12px; }
    .candidate-row { display: grid; grid-template-columns: 34px 42px 58px 42px 42px 54px 54px; gap: 6px; align-items: center; padding: 5px 0; border-top: 1px solid #26303a; }
    .candidate-head { color: #9facb8; font-size: 10px; text-transform: uppercase; border-top: 0; padding-top: 0; }
    .flag { color: #f0d77b; }
    .muted { color: #9facb8; font-size: 12px; }
    .runtime-ok { color: #7ee0a0; }
    .runtime-warn { color: #f0d77b; }
    .runtime-bad { color: #ff8a8a; }
    @media (max-width: 980px) { main { grid-template-columns: 1fr; } aside { order: -1; } }
  </style>
</head>
<body>
<header>
  <h1>Loading counter</h1>
  <div class="muted" id="status">idle</div>
</header>
<main>
  <div class="video-wrap" id="videoWrap">
    <img id="frame" alt="processed frame">
    <div id="roiBox"></div>
  </div>
  <aside>
    <section>
      <div class="grid">
        <div><label>Video</label><select id="video"></select></div>
        <div><label>Device</label><select id="device"><option value="auto">auto</option><option value="0">cuda:0</option><option value="cpu">cpu</option></select></div>
      </div>
      <button class="btn-neutral action-block" onclick="chooseVideoFile()">Open video file...</button>
      <input id="videoFile" type="file" accept=".mp4,.avi,.mov,.mkv,video/*" style="display:none">
      <div class="field"><label>Model weights</label><select id="model"></select></div>
      <button class="btn-neutral action-block" onclick="chooseModelFile()">Open weights file...</button>
      <input id="modelFile" type="file" accept=".pt,.engine" style="display:none">
      <div class="grid">
        <div><label>Conf</label><input id="conf" type="number" min="0.05" max="0.9" step="0.05" value="0.25"></div>
        <div><label>imgsz</label><select id="imgsz"><option value="640">640</option><option value="736" selected>736</option><option value="960">960</option></select></div>
      </div>
      <label class="toggle"><input id="realtime" type="checkbox" checked> Realtime mode</label>
      <div class="grid">
        <div><label>AI FPS</label><input id="aiFps" type="number" min="1" max="30" step="1" value="8"></div>
        <div><label>Stride</label><input id="stride" type="number" min="1" max="30" step="1" value="5"></div>
      </div>
      <label class="toggle"><input id="ocrEnabled" type="checkbox"> Enable plate OCR</label>
      <div class="grid">
        <div><label>OCR interval</label><input id="ocrInterval" type="number" min="1" max="300" step="1" value="30"></div>
        <div><label>OCR queue</label><input id="ocrQueueSize" type="number" min="1" max="64" step="1" value="8"></div>
      </div>
      <div class="grid">
        <button class="btn-start" onclick="start()">Start</button>
        <button class="btn-stop" onclick="stop()">Stop</button>
      </div>
      <div class="grid">
        <button class="btn-pause" onclick="pause(true)">Pause</button>
        <button class="btn-resume" onclick="pause(false)">Resume</button>
      </div>
    </section>
    <section>
      <div class="muted">Total</div>
      <div class="big" id="total">0</div>
      <div class="muted" id="ocrStatus">OCR: off</div>
      <div id="counts"></div>
    </section>
    <section>
      <div class="row">
        <div><label>Truck ID</label><input id="truckId" value="truck_1"></div>
        <button class="btn-plus" onclick="adjust(1)">+1</button>
        <button class="btn-minus" onclick="adjust(-1)">-1</button>
      </div>
    </section>
    <section>
      <label>Seek frame</label>
      <div class="row">
        <input id="seekFrame" type="number" min="0" step="1" value="0">
        <button class="btn-neutral" onclick="seekRel(-250)">Back</button>
        <button class="btn-neutral" onclick="seekRel(250)">Forward</button>
      </div>
      <button class="btn-neutral action-block" onclick="seekAbs()">Go to frame</button>
      <div class="muted" id="progress"></div>
      <div class="muted" id="runtimeDiag"></div>
    </section>
    <section>
      <div class="grid">
        <button class="btn-roi" onclick="enableRoi()">Draw ROI</button>
        <button class="btn-clear" onclick="clearRoi()">Clear ROI</button>
      </div>
      <div class="muted">Drag over the video to limit detection area.</div>
    </section>
    <section>
      <div class="muted">Events</div>
      <div class="events" id="events"></div>
    </section>
    <section>
      <div class="grid">
        <div class="muted">UID Candidates</div>
        <button class="btn-neutral" onclick="copyCandidates()">Copy</button>
      </div>
      <div id="candidates" tabindex="0"></div>
    </section>
  </aside>
</main>
<script>
let state = {};
let drawRoi = false;
let dragStart = null;
let frameLoading = false;
let lastCandidatesText = "";

async function api(path, body) {
  const res = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {})});
  if (!res.ok) alert(await res.text());
}
async function loadConfig() {
  const cfg = await (await fetch('/api/config')).json();
  const video = document.getElementById('video');
  video.innerHTML = cfg.videos.map(name => `<option value="${name}">${name}</option>`).join('');
  const model = document.getElementById('model');
  const models = cfg.models && cfg.models.length ? cfg.models : [cfg.default_model];
  model.innerHTML = models.map(name => `<option value="${name}">${name}</option>`).join('');
  model.value = models.includes(cfg.default_model) ? cfg.default_model : models[0];
}
async function uploadSelectedFile(inputId, endpoint, selectId) {
  const input = document.getElementById(inputId);
  if (!input.files.length) return;
  const form = new FormData();
  form.append('file', input.files[0]);
  const res = await fetch(endpoint, {method: 'POST', body: form});
  if (!res.ok) {
    alert(await res.text());
    return;
  }
  const data = await res.json();
  const select = document.getElementById(selectId);
  if (![...select.options].some(option => option.value === data.path)) {
    select.add(new Option(data.path, data.path));
  }
  select.value = data.path;
}
function chooseVideoFile() {
  document.getElementById('videoFile').click();
}
function chooseModelFile() {
  document.getElementById('modelFile').click();
}
async function start() {
  await api('/api/start', {
    video: document.getElementById('video').value,
    model: document.getElementById('model').value,
    conf: Number(document.getElementById('conf').value),
    stride: Number(document.getElementById('stride').value),
    imgsz: Number(document.getElementById('imgsz').value),
    realtime: document.getElementById('realtime').checked,
    ai_fps: Number(document.getElementById('aiFps').value),
    device: document.getElementById('device').value,
    ocr_enabled: document.getElementById('ocrEnabled').checked,
    ocr_interval: Number(document.getElementById('ocrInterval').value),
    ocr_queue_size: Number(document.getElementById('ocrQueueSize').value)
  });
}
document.getElementById('videoFile').addEventListener('change', () => uploadSelectedFile('videoFile', '/api/upload-video', 'video'));
document.getElementById('modelFile').addEventListener('change', () => uploadSelectedFile('modelFile', '/api/upload-model', 'model'));
function stop() { api('/api/stop'); }
function pause(paused) { api('/api/pause', {paused}); }
function adjust(delta) { api('/api/adjust', {truck_id: document.getElementById('truckId').value, delta}); }
function seekAbs() { api('/api/seek', {frame_index: Number(document.getElementById('seekFrame').value)}); }
function seekRel(delta) { api('/api/seek', {frame_index: Math.max(0, (state.frame_index || 0) + delta)}); }
function enableRoi() { drawRoi = true; }
function clearRoi() { document.getElementById('roiBox').style.display = 'none'; api('/api/roi', {roi: null}); }

function candidatesToText(candidates) {
  const header = ['uid', 'track_id', 'truck_id', 'min_inside_ratio', 'max_inside_ratio', 'last_seen_frame', 'counted', 'ignored_initial_inside', 'recovered_crossing'];
  const rows = (candidates || []).map(item => [
    item.uid,
    item.track_id ?? '',
    item.truck_id,
    item.min_inside_ratio,
    item.max_inside_ratio,
    item.last_seen_frame,
    item.counted ? '1' : '0',
    item.ignored_initial_inside ? '1' : '0',
    item.recovered_crossing ? '1' : '0'
  ]);
  return [header, ...rows].map(row => row.join('\t')).join('\n');
}

async function copyCandidates() {
  await navigator.clipboard.writeText(lastCandidatesText || candidatesToText(state.candidates || []));
}

function candidateSelectionActive() {
  const container = document.getElementById('candidates');
  const selection = window.getSelection();
  return document.activeElement === container || (selection && !selection.isCollapsed && container.contains(selection.anchorNode));
}

function updateRoiBox(rect) {
  const box = document.getElementById('roiBox');
  box.style.display = 'block';
  box.style.left = rect.x + 'px';
  box.style.top = rect.y + 'px';
  box.style.width = rect.w + 'px';
  box.style.height = rect.h + 'px';
}
document.getElementById('videoWrap').addEventListener('mousedown', ev => {
  if (!drawRoi) return;
  const bounds = ev.currentTarget.getBoundingClientRect();
  dragStart = {x: ev.clientX - bounds.left, y: ev.clientY - bounds.top, bounds};
});
document.getElementById('videoWrap').addEventListener('mousemove', ev => {
  if (!dragStart) return;
  const x = ev.clientX - dragStart.bounds.left;
  const y = ev.clientY - dragStart.bounds.top;
  updateRoiBox({x: Math.min(dragStart.x, x), y: Math.min(dragStart.y, y), w: Math.abs(x - dragStart.x), h: Math.abs(y - dragStart.y)});
});
document.getElementById('videoWrap').addEventListener('mouseup', ev => {
  if (!dragStart) return;
  const x = ev.clientX - dragStart.bounds.left;
  const y = ev.clientY - dragStart.bounds.top;
  const rect = {x: Math.min(dragStart.x, x), y: Math.min(dragStart.y, y), w: Math.abs(x - dragStart.x), h: Math.abs(y - dragStart.y)};
  dragStart = null;
  drawRoi = false;
  if (rect.w < 10 || rect.h < 10) return;
  updateRoiBox(rect);
  const wrap = document.getElementById('videoWrap').getBoundingClientRect();
  api('/api/roi', {roi: {x: rect.x / wrap.width, y: rect.y / wrap.height, w: rect.w / wrap.width, h: rect.h / wrap.height}});
});

async function refresh() {
  try {
    state = await (await fetch('/api/state')).json();
    document.getElementById('status').textContent = `${state.status} frame=${state.frame_index || 0}`;
    document.getElementById('total').textContent = state.total || 0;
    document.getElementById('ocrStatus').textContent = `OCR: ${state.ocr_status || 'off'}`;
    const seekFrame = document.getElementById('seekFrame');
    if (document.activeElement !== seekFrame) seekFrame.value = state.frame_index || 0;
    document.getElementById('progress').textContent = `${Math.round(state.time_sec || 0)} sec / ${state.frame_count || 0} frames`;
    const runtimeDiag = document.getElementById('runtimeDiag');
    const lagSec = Number(state.current_lag_sec || 0);
    const maxLagSec = Number(state.max_lag_sec || 0);
    const skipped = Number(state.realtime_skipped_frames || 0);
    runtimeDiag.textContent = `AI ${Number(state.effective_ai_fps || 0).toFixed(1)} fps | lag ${lagSec.toFixed(2)}s max ${maxLagSec.toFixed(2)}s | skipped ${skipped}`;
    runtimeDiag.className = `muted ${lagSec > 1.5 || skipped > 0 ? 'runtime-bad' : lagSec > 0.5 ? 'runtime-warn' : 'runtime-ok'}`;
    const rows = state.truck_rows || [];
    document.getElementById('counts').innerHTML = `
      <div class="truck-table">
        <div class="truck-row truck-head"><span>Truck</span><span>Auto</span><span>Manual</span><span>Total</span><span>Plate</span></div>
        ${rows.map(row => `<div class="truck-row"><span>${row.truck_id}</span><span>${row.auto}</span><span>${row.manual}</span><b>${row.total}</b><span class="plate">${row.plate || '-'}</span></div>`).join('')}
      </div>`;
    document.getElementById('events').innerHTML = (state.events || []).slice().reverse().map(e => `<div>${Math.round(e.time_sec)}s ${e.truck_id} uid=${e.box_uid} track=${e.track_id}</div>`).join('');
    const candidates = state.candidates || [];
    lastCandidatesText = candidatesToText(candidates);
    if (!candidateSelectionActive()) {
      document.getElementById('candidates').innerHTML = `
        <div class="candidate-table">
          <div class="candidate-row candidate-head"><span>UID</span><span>Track</span><span>Truck</span><span>Min</span><span>Max</span><span>Last</span><span>Flags</span></div>
          ${candidates.map(item => `<div class="candidate-row"><span>${item.uid}</span><span>${item.track_id ?? '-'}</span><span>${item.truck_id}</span><span>${item.min_inside_ratio}</span><span>${item.max_inside_ratio}</span><span>${item.last_seen_frame}</span><span class="flag">${item.counted ? 'C' : ''}${item.ignored_initial_inside ? 'I' : ''}${item.recovered_crossing ? 'R' : ''}</span></div>`).join('')}
        </div>`;
    }
    if (state.error) document.getElementById('status').textContent += ` error: ${state.error}`;
  } catch (e) {}
}
function refreshFrame() {
  if (frameLoading || state.status === 'idle') return;
  frameLoading = true;
  const img = new Image();
  img.onload = () => {
    document.getElementById('frame').src = img.src;
    frameLoading = false;
  };
  img.onerror = () => {
    frameLoading = false;
  };
  img.src = `/frame.jpg?t=${Date.now()}`;
}
loadConfig();
setInterval(refresh, 700);
setInterval(refreshFrame, 50);
</script>
</body>
</html>
"""
