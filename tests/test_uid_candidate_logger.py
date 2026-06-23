import csv
import sys
import tempfile
import unittest
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parents[1] / "live_count_gpu_package"
sys.path.insert(0, str(PACKAGE_DIR))

from live_count_app import UidCandidateLogger


class UidCandidateLoggerTests(unittest.TestCase):
    def test_writes_candidate_rows_with_header(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "uid_candidates.csv"
            logger = UidCandidateLogger(path)
            logger.reset()

            logger.log(
                19940,
                [
                    {
                        "uid": 8,
                        "track_id": 28,
                        "truck_id": "truck_1",
                        "first_seen_frame": 19602,
                        "last_seen_frame": 19940,
                        "min_inside_ratio": 0.579,
                        "max_inside_ratio": 1.0,
                        "counted": True,
                        "ignored_initial_inside": False,
                        "recovered_crossing": True,
                    }
                ],
            )

            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["frame_index"], "19940")
        self.assertEqual(rows[0]["uid"], "8")
        self.assertEqual(rows[0]["track_id"], "28")
        self.assertEqual(rows[0]["truck_id"], "truck_1")
        self.assertEqual(rows[0]["recovered_crossing"], "True")

    def test_does_not_duplicate_same_frame(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "uid_candidates.csv"
            logger = UidCandidateLogger(path)
            logger.reset()

            candidate = {"uid": 1, "truck_id": "truck_1"}
            logger.log(100, [candidate])
            logger.log(100, [candidate])

            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 1)

    def test_log_io_errors_do_not_stop_processing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            logger = UidCandidateLogger(Path(temp_dir))

            logger.log(100, [{"uid": 1, "truck_id": "truck_1"}])

        self.assertTrue(logger.last_error)


if __name__ == "__main__":
    unittest.main()
