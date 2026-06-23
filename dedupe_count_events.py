import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from fridge_counter import Box


@dataclass
class EventRow:
    row: dict[str, str]
    frame_index: int
    track_id: int
    zone_id: str
    fridge_box: Box


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Suppress duplicate count events in an existing report.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--review-html", required=True)
    parser.add_argument("--split-frame", type=int, required=True)
    parser.add_argument("--duplicate-window-frames", type=int, default=300)
    parser.add_argument("--duplicate-center-distance", type=float, default=160.0)
    return parser.parse_args()


def parse_box(raw: str) -> Box:
    import json

    data = json.loads(raw)
    return Box(float(data["x1"]), float(data["y1"]), float(data["x2"]), float(data["y2"]))


def distance(a: Box, b: Box) -> float:
    ax, ay = a.center
    bx, by = b.center
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def read_events(path: Path) -> list[EventRow]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = []
        for row in csv.DictReader(file):
            rows.append(
                EventRow(
                    row=row,
                    frame_index=int(row["frame_index"]),
                    track_id=int(row["track_id"]),
                    zone_id=row["zone_id"],
                    fridge_box=parse_box(row["fridge_box"]),
                )
            )
        return sorted(rows, key=lambda event: event.frame_index)


def dedupe_events(events: list[EventRow], window: int, max_distance: float) -> tuple[list[EventRow], list[EventRow]]:
    kept: list[EventRow] = []
    suppressed: list[EventRow] = []
    last_kept_by_zone: dict[str, EventRow] = {}

    for event in events:
        last = last_kept_by_zone.get(event.zone_id)
        is_duplicate = False
        if last is not None:
            frame_gap = event.frame_index - last.frame_index
            is_duplicate = 0 <= frame_gap <= window and distance(event.fridge_box, last.fridge_box) <= max_distance

        if is_duplicate:
            event.row["suppressed_duplicate"] = "true"
            suppressed.append(event)
        else:
            event.row["suppressed_duplicate"] = "false"
            kept.append(event)
            last_kept_by_zone[event.zone_id] = event

    return kept, suppressed


def write_csv(path: Path, kept: list[EventRow], suppressed: list[EventRow], split_frame: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = kept + suppressed
    if not rows:
        return
    fieldnames = list(rows[0].row.keys())
    for field in ["temporal_truck", "suppressed_duplicate"]:
        if field not in fieldnames:
            fieldnames.append(field)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for event in sorted(rows, key=lambda item: item.frame_index):
            event.row["temporal_truck"] = "temporal_truck_1" if event.frame_index <= split_frame else "temporal_truck_2"
            writer.writerow(event.row)


def rel_path(path: str, review_html: Path) -> str:
    try:
        return str(Path(path).relative_to(review_html.parent)).replace("\\", "/")
    except ValueError:
        return path.replace("\\", "/")


def write_review(path: Path, kept: list[EventRow], suppressed: list[EventRow], split_frame: int) -> None:
    truck1 = [event for event in kept if event.frame_index <= split_frame]
    truck2 = [event for event in kept if event.frame_index > split_frame]

    def section(title: str, rows: list[EventRow]) -> str:
        cards = []
        for event in rows:
            src = rel_path(event.row["event_frame_path"], path)
            cards.append(
                f"<a class='card' href='{src}'><img src='{src}'>"
                f"<span>track {event.track_id}<br>frame {event.frame_index}</span></a>"
            )
        return f"<h2>{title} ({len(rows)})</h2><div class='grid'>{''.join(cards)}</div>"

    suppressed_rows = "".join(
        f"<tr><td>{event.frame_index}</td><td>{event.track_id}</td><td>{event.zone_id}</td></tr>"
        for event in suppressed
    )
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Deduped Count Review</title>
<style>body{{font-family:Arial,sans-serif;margin:24px;background:#f6f7f9;color:#16181d}}.summary,table{{background:white}}.summary{{padding:16px;border:1px solid #d9dde5;border-radius:6px}}.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}}.card{{display:block;background:white;border:1px solid #d9dde5;border-radius:6px;text-decoration:none;color:#16181d;overflow:hidden}}.card img{{width:100%;display:block}}.card span{{display:block;padding:8px;font-size:13px}}td,th{{border:1px solid #d9dde5;padding:6px 8px}}table{{border-collapse:collapse;width:100%;margin:16px 0}}th{{background:#eef1f5}}</style>
</head><body>
<h1>Deduped Count Review</h1>
<div class="summary"><b>Kept total:</b> {len(kept)}<br><b>Suppressed duplicates:</b> {len(suppressed)}<br><b>Truck 1:</b> {len(truck1)}<br><b>Truck 2:</b> {len(truck2)}</div>
<h2>Suppressed duplicate events</h2><table><tr><th>Frame</th><th>Track</th><th>Zone</th></tr>{suppressed_rows}</table>
{section("Temporal truck 1", truck1)}
{section("Temporal truck 2", truck2)}
</body></html>"""
    path.write_text(html, encoding="utf-8")


def main() -> None:
    args = parse_args()
    events = read_events(Path(args.input_csv))
    kept, suppressed = dedupe_events(events, args.duplicate_window_frames, args.duplicate_center_distance)
    output_csv = Path(args.output_csv)
    review_html = Path(args.review_html)
    write_csv(output_csv, kept, suppressed, args.split_frame)
    write_review(review_html, kept, suppressed, args.split_frame)
    print(
        {
            "kept_total": len(kept),
            "suppressed_duplicates": len(suppressed),
            "truck_1": len([event for event in kept if event.frame_index <= args.split_frame]),
            "truck_2": len([event for event in kept if event.frame_index > args.split_frame]),
            "output_csv": str(output_csv),
            "review_html": str(review_html),
        }
    )


if __name__ == "__main__":
    main()
