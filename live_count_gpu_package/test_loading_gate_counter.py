import unittest

from fridge_counter import Box
from live_count_app import Detection, LoadingGateCounter, runtime_diagnostics


CLASS_FRIDGE = "fridge_box"


def fridge(track_id, box):
    return Detection(CLASS_FRIDGE, track_id, box, 0.9)


class LoadingGateCounterTests(unittest.TestCase):
    def setUp(self):
        self.zone = ("truck_1", Box(100, 100, 200, 200))

    def test_requires_two_inside_observations_before_counting(self):
        counter = LoadingGateCounter(max_missing_frames=30)

        self.assertIsNone(counter.update([fridge(1, Box(40, 120, 140, 170))], [self.zone], 0))
        self.assertIsNone(counter.update([fridge(1, Box(86, 120, 186, 170))], [self.zone], 5))

        event = counter.update([fridge(1, Box(84, 120, 184, 170))], [self.zone], 10)

        self.assertIsNotNone(event)
        self.assertEqual(counter.counts_by_zone["truck_1"], 1)

    def test_suppresses_nearby_duplicate_after_recent_count(self):
        counter = LoadingGateCounter(max_missing_frames=30)

        counter.update([fridge(10, Box(40, 120, 90, 170)), fridge(11, Box(45, 125, 95, 175))], [self.zone], 0)
        counter.update([fridge(10, Box(120, 120, 170, 170)), fridge(11, Box(50, 125, 100, 175))], [self.zone], 5)
        first_event = counter.update([fridge(10, Box(120, 120, 170, 170)), fridge(11, Box(55, 125, 105, 175))], [self.zone], 10)

        self.assertIsNotNone(first_event)
        self.assertEqual(counter.counts_by_zone["truck_1"], 1)

        duplicate_event = counter.update([fridge(11, Box(122, 122, 172, 172))], [self.zone], 20)

        self.assertIsNone(duplicate_event)
        self.assertEqual(counter.counts_by_zone["truck_1"], 1)

    def test_runtime_diagnostics_reports_realtime_lag_and_skips(self):
        diagnostics = runtime_diagnostics(
            fps=25.0,
            ai_frame_count=120,
            elapsed_seconds=12.0,
            current_lag_frames=38,
            max_lag_frames=60,
            realtime_seek_count=3,
            realtime_skipped_frames=150,
        )

        self.assertEqual(diagnostics["effective_ai_fps"], 10.0)
        self.assertEqual(diagnostics["current_lag_sec"], 1.52)
        self.assertEqual(diagnostics["max_lag_sec"], 2.4)
        self.assertEqual(diagnostics["realtime_seek_count"], 3)
        self.assertEqual(diagnostics["realtime_skipped_frames"], 150)

    def test_runtime_diagnostics_handles_zero_elapsed_and_fps(self):
        diagnostics = runtime_diagnostics(
            fps=0.0,
            ai_frame_count=5,
            elapsed_seconds=0.0,
            current_lag_frames=10,
            max_lag_frames=10,
            realtime_seek_count=0,
            realtime_skipped_frames=0,
        )

        self.assertEqual(diagnostics["effective_ai_fps"], 0.0)
        self.assertEqual(diagnostics["current_lag_sec"], 0.0)
        self.assertEqual(diagnostics["max_lag_sec"], 0.0)


if __name__ == "__main__":
    unittest.main()
