import sys
import unittest
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parents[1] / "live_count_gpu_package"
sys.path.insert(0, str(PACKAGE_DIR))

from fridge_counter import Box
from live_count_app import CLASS_FRIDGE, Detection, LoadingGateCounter


class LoadingGateCounterTests(unittest.TestCase):
    def test_default_mode_does_not_count_box_first_seen_inside(self):
        counter = LoadingGateCounter()
        detections = [Detection(CLASS_FRIDGE, 1, Box(120, 120, 180, 180), 0.9)]
        zones = [("truck_1", Box(100, 100, 200, 200))]

        self.assertIsNone(counter.update(detections, zones, frame_index=10))
        self.assertEqual(counter.counts_by_zone, {"truck_1": 0})

    def test_realtime_mode_uses_same_initial_inside_guard(self):
        counter = LoadingGateCounter()
        detections = [Detection(CLASS_FRIDGE, 1, Box(120, 120, 180, 180), 0.9)]
        zones = [("truck_1", Box(100, 100, 200, 200))]

        event = counter.update(detections, zones, frame_index=10)

        self.assertIsNone(event)
        self.assertEqual(counter.counts_by_zone, {"truck_1": 0})

    def test_counts_same_track_after_short_detection_gap_during_crossing(self):
        counter = LoadingGateCounter(max_missing_frames=120)
        zones = [("truck_1", Box(100, 100, 200, 200))]

        outside = [Detection(CLASS_FRIDGE, 42, Box(10, 120, 60, 180), 0.9)]
        inside = [Detection(CLASS_FRIDGE, 42, Box(120, 120, 180, 180), 0.9)]

        self.assertIsNone(counter.update(outside, zones, frame_index=100))
        self.assertIsNone(counter.update(inside, zones, frame_index=180))
        event = counter.update(inside, zones, frame_index=182)

        self.assertIsNotNone(event)
        self.assertEqual(event["track_id"], 42)
        self.assertEqual(counter.counts_by_zone, {"truck_1": 1})

    def test_counts_same_track_seen_before_gate_then_after_gap_inside(self):
        counter = LoadingGateCounter(max_missing_frames=120)
        zones = [("truck_1", Box(100, 100, 200, 200))]

        before_gate = [Detection(CLASS_FRIDGE, 77, Box(-180, 120, -120, 180), 0.9)]
        inside = [Detection(CLASS_FRIDGE, 77, Box(120, 120, 180, 180), 0.9)]

        self.assertIsNone(counter.update(before_gate, zones, frame_index=100))
        self.assertIsNone(counter.update(inside, zones, frame_index=180))
        event = counter.update(inside, zones, frame_index=182)

        self.assertIsNotNone(event)
        self.assertEqual(event["track_id"], 77)
        self.assertEqual(counter.counts_by_zone, {"truck_1": 1})

    def test_merges_new_inside_track_with_prior_partial_crossing_candidate(self):
        counter = LoadingGateCounter(max_missing_frames=120)
        zones = [("truck_1", Box(100, 100, 200, 200))]

        before_gate = [Detection(CLASS_FRIDGE, 6, Box(-180, 120, -120, 180), 0.9)]
        partial = [Detection(CLASS_FRIDGE, 6, Box(-60, 120, 130, 180), 0.9)]
        inside_new_track = [Detection(CLASS_FRIDGE, 16, Box(120, 120, 180, 180), 0.9)]

        self.assertIsNone(counter.update(before_gate, zones, frame_index=100))
        self.assertIsNone(counter.update(partial, zones, frame_index=120))
        self.assertIsNone(counter.update(inside_new_track, zones, frame_index=180))
        event = counter.update(inside_new_track, zones, frame_index=182)

        self.assertIsNotNone(event)
        self.assertEqual(event["box_uid"], 1)
        self.assertEqual(event["track_id"], 16)
        self.assertEqual(counter.counts_by_zone, {"truck_1": 1})

    def test_fallback_uses_retained_partial_candidate_after_long_occlusion(self):
        counter = LoadingGateCounter(max_missing_frames=120)
        zones = [("truck_1", Box(100, 100, 200, 200))]

        before_gate = [Detection(CLASS_FRIDGE, 9, Box(-40, 120, 130, 180), 0.9)]
        partial = [Detection(CLASS_FRIDGE, 9, Box(4, 120, 194, 180), 0.9)]
        inside_new_track = [Detection(CLASS_FRIDGE, 19, Box(70, 120, 243, 180), 0.9)]
        fully_inside_new_track = [Detection(CLASS_FRIDGE, 19, Box(115, 120, 190, 180), 0.9)]

        self.assertIsNone(counter.update(before_gate, zones, frame_index=100))
        self.assertIsNone(counter.update(partial, zones, frame_index=120))
        self.assertIsNone(counter.update(inside_new_track, zones, frame_index=360))
        self.assertIsNone(counter.update(fully_inside_new_track, zones, frame_index=361))
        event = counter.update(fully_inside_new_track, zones, frame_index=362)

        self.assertIsNotNone(event)
        self.assertEqual(event["box_uid"], 1)
        self.assertEqual(event["track_id"], 19)
        self.assertEqual(counter.counts_by_zone, {"truck_1": 1})

    def test_fallback_counts_candidate_first_seen_mid_crossing(self):
        counter = LoadingGateCounter(max_missing_frames=120)
        zones = [("truck_1", Box(100, 100, 200, 200))]

        mid_crossing = [Detection(CLASS_FRIDGE, 8, Box(0, 120, 230, 180), 0.9)]
        later_partial = [Detection(CLASS_FRIDGE, 8, Box(0, 120, 217, 180), 0.9)]
        inside_new_track = [Detection(CLASS_FRIDGE, 28, Box(60, 120, 233, 180), 0.9)]
        fully_inside_new_track = [Detection(CLASS_FRIDGE, 28, Box(115, 120, 190, 180), 0.9)]

        self.assertIsNone(counter.update(mid_crossing, zones, frame_index=100))
        self.assertIsNone(counter.update(later_partial, zones, frame_index=120))
        self.assertIsNone(counter.update(inside_new_track, zones, frame_index=360))
        self.assertIsNone(counter.update(fully_inside_new_track, zones, frame_index=361))
        event = counter.update(fully_inside_new_track, zones, frame_index=362)

        self.assertIsNotNone(event)
        self.assertEqual(event["box_uid"], 1)
        self.assertEqual(event["track_id"], 28)
        self.assertEqual(counter.counts_by_zone, {"truck_1": 1})

    def test_counts_same_track_first_seen_mid_crossing_then_reaches_threshold(self):
        counter = LoadingGateCounter(max_missing_frames=120)
        zones = [("truck_1", Box(100, 100, 200, 200))]

        mid_crossing = [Detection(CLASS_FRIDGE, 2257, Box(0, 120, 230, 180), 0.9)]
        nearly_countable = [Detection(CLASS_FRIDGE, 2257, Box(51, 120, 200, 180), 0.9)]
        countable = [Detection(CLASS_FRIDGE, 2257, Box(73, 120, 200, 180), 0.9)]

        self.assertIsNone(counter.update(mid_crossing, zones, frame_index=189066))
        self.assertIsNone(counter.update(nearly_countable, zones, frame_index=189070))
        self.assertIsNone(counter.update(countable, zones, frame_index=189072))
        event = counter.update(countable, zones, frame_index=189074)

        self.assertIsNotNone(event)
        self.assertEqual(event["box_uid"], 1)
        self.assertEqual(event["track_id"], 2257)
        self.assertEqual(counter.counts_by_zone, {"truck_1": 1})

    def test_active_candidates_reports_uid_tracking_state(self):
        counter = LoadingGateCounter(max_missing_frames=120)
        zones = [("truck_1", Box(100, 100, 200, 200))]
        detections = [Detection(CLASS_FRIDGE, 77, Box(-180, 120, -120, 180), 0.9)]

        counter.update(detections, zones, frame_index=100)

        self.assertEqual(
            counter.active_candidates(),
            [
                {
                    "uid": 1,
                    "track_id": 77,
                    "truck_id": "truck_1",
                    "first_seen_frame": 100,
                    "last_seen_frame": 100,
                    "min_inside_ratio": 0.0,
                    "max_inside_ratio": 0.0,
                    "counted": False,
                    "ignored_initial_inside": False,
                    "recovered_crossing": False,
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
