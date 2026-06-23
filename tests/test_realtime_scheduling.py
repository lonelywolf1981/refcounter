import sys
import unittest
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parents[1] / "live_count_gpu_package"
sys.path.insert(0, str(PACKAGE_DIR))

from live_count_app import HTML, counter_missing_frames, realtime_target_frame, should_realtime_seek, should_run_ai


class RealtimeSchedulingTests(unittest.TestCase):
    def test_realtime_target_frame_advances_with_elapsed_time(self):
        self.assertEqual(
            realtime_target_frame(base_frame=100, fps=20.0, elapsed_seconds=2.5, frame_count=1000),
            150,
        )

    def test_realtime_target_frame_clamps_to_last_frame(self):
        self.assertEqual(
            realtime_target_frame(base_frame=990, fps=20.0, elapsed_seconds=2.5, frame_count=1000),
            999,
        )

    def test_should_run_ai_on_first_frame_and_interval_frames(self):
        self.assertTrue(should_run_ai(frame_index=10, next_ai_frame=10))
        self.assertFalse(should_run_ai(frame_index=14, next_ai_frame=15))
        self.assertTrue(should_run_ai(frame_index=15, next_ai_frame=15))

    def test_realtime_seek_only_when_lag_exceeds_threshold(self):
        self.assertFalse(should_realtime_seek(frame_index=100, target_frame=103, threshold_frames=5))
        self.assertTrue(should_realtime_seek(frame_index=100, target_frame=106, threshold_frames=5))

    def test_html_uses_fast_frame_refresh_separate_from_state_refresh(self):
        self.assertIn("refreshFrame", HTML)
        self.assertIn("setInterval(refreshFrame, 50)", HTML)
        self.assertIn("setInterval(refresh, 700)", HTML)

    def test_html_does_not_overwrite_seek_input_while_focused(self):
        self.assertIn("document.activeElement !== seekFrame", HTML)

    def test_html_renders_uid_candidate_diagnostics(self):
        self.assertIn("UID Candidates", HTML)
        self.assertIn("state.candidates", HTML)
        self.assertIn("ignored_initial_inside", HTML)

    def test_html_can_copy_uid_candidates_without_selection(self):
        self.assertIn("copyCandidates", HTML)
        self.assertIn("navigator.clipboard.writeText", HTML)
        self.assertIn("candidateSelectionActive", HTML)

    def test_realtime_counter_keeps_longer_candidate_window(self):
        self.assertEqual(counter_missing_frames(fps=20.0, realtime=False), 40)
        self.assertEqual(counter_missing_frames(fps=20.0, realtime=True), 160)


if __name__ == "__main__":
    unittest.main()
