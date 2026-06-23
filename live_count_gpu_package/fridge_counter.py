from dataclasses import dataclass
from typing import Dict, Optional, Set


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def contains_center_of(self, other: "Box") -> bool:
        x, y = other.center
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def contains_box(self, other: "Box") -> bool:
        return (
            self.x1 <= other.x1
            and self.y1 <= other.y1
            and self.x2 >= other.x2
            and self.y2 >= other.y2
        )


@dataclass
class TrackState:
    first_seen_inside_zone: bool
    was_inside_zone: bool
    counted_frame: Optional[int] = None


@dataclass(frozen=True)
class ZoneCountEvent:
    track_id: int
    zone_id: str
    frame_index: int
    fridge_box: Optional[Box] = None


class FridgeZoneCounter:
    def __init__(self) -> None:
        self._tracks: Dict[int, TrackState] = {}
        self.counted_track_ids: Set[int] = set()
        self.ignored_track_ids: Set[int] = set()

    @property
    def count(self) -> int:
        return len(self.counted_track_ids)

    def update_track(self, track_id: int, fridge_box: Box, zone_box: Box, frame_index: int) -> bool:
        is_inside_zone = zone_box.contains_box(fridge_box)

        if track_id not in self._tracks:
            self._tracks[track_id] = TrackState(
                first_seen_inside_zone=is_inside_zone,
                was_inside_zone=is_inside_zone,
            )
            if is_inside_zone:
                self.ignored_track_ids.add(track_id)
            return False

        state = self._tracks[track_id]
        entered_zone = is_inside_zone and not state.was_inside_zone
        state.was_inside_zone = is_inside_zone

        if state.first_seen_inside_zone or track_id in self.counted_track_ids:
            return False

        if entered_zone:
            state.counted_frame = frame_index
            self.counted_track_ids.add(track_id)
            return True

        return False


@dataclass
class MultiZoneTrackState:
    first_seen_inside_zone: bool
    current_zone_id: Optional[str]
    counted_zone_id: Optional[str] = None
    counted_frame: Optional[int] = None


class MultiZoneFridgeCounter:
    def __init__(self, duplicate_window_frames: int = 0, duplicate_center_distance: float = 0.0) -> None:
        self._tracks: Dict[int, MultiZoneTrackState] = {}
        self._last_events_by_zone: Dict[str, ZoneCountEvent] = {}
        self.duplicate_window_frames = duplicate_window_frames
        self.duplicate_center_distance = duplicate_center_distance
        self.counted_track_ids: Set[int] = set()
        self.suppressed_duplicate_track_ids: Set[int] = set()
        self.ignored_track_ids: Set[int] = set()
        self.counts_by_zone: Dict[str, int] = {}

    def update_track(
        self,
        track_id: int,
        fridge_box: Box,
        zones: list[tuple[str, Box]],
        frame_index: int,
    ) -> Optional[ZoneCountEvent]:
        for zone_id, _ in zones:
            self.counts_by_zone.setdefault(zone_id, 0)

        current_zone_id = self._find_containing_zone(fridge_box, zones)
        is_inside_zone = current_zone_id is not None

        if track_id not in self._tracks:
            self._tracks[track_id] = MultiZoneTrackState(
                first_seen_inside_zone=is_inside_zone,
                current_zone_id=current_zone_id,
            )
            if is_inside_zone:
                self.ignored_track_ids.add(track_id)
            return None

        state = self._tracks[track_id]
        entered_zone = current_zone_id is not None and state.current_zone_id is None
        state.current_zone_id = current_zone_id

        if state.first_seen_inside_zone or track_id in self.counted_track_ids:
            return None

        if entered_zone:
            if self._is_duplicate_event(track_id, current_zone_id, fridge_box, frame_index):
                self.suppressed_duplicate_track_ids.add(track_id)
                return None

            state.counted_zone_id = current_zone_id
            state.counted_frame = frame_index
            self.counted_track_ids.add(track_id)
            self.counts_by_zone[current_zone_id] = self.counts_by_zone.get(current_zone_id, 0) + 1
            event = ZoneCountEvent(
                track_id=track_id,
                zone_id=current_zone_id,
                frame_index=frame_index,
                fridge_box=fridge_box,
            )
            self._last_events_by_zone[current_zone_id] = event
            return event

        return None

    def _is_duplicate_event(self, track_id: int, zone_id: str, fridge_box: Box, frame_index: int) -> bool:
        if self.duplicate_window_frames <= 0 or self.duplicate_center_distance <= 0:
            return False

        last_event = self._last_events_by_zone.get(zone_id)
        if last_event is None or last_event.fridge_box is None:
            return False
        if last_event.track_id == track_id:
            return False

        frame_gap = frame_index - last_event.frame_index
        if frame_gap < 0 or frame_gap > self.duplicate_window_frames:
            return False

        x1, y1 = fridge_box.center
        x2, y2 = last_event.fridge_box.center
        center_distance = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
        return center_distance <= self.duplicate_center_distance

    @staticmethod
    def _find_containing_zone(fridge_box: Box, zones: list[tuple[str, Box]]) -> Optional[str]:
        for zone_id, zone_box in zones:
            if zone_box.contains_box(fridge_box):
                return zone_id
        return None
