import sys
import time
import unittest
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parents[1] / "live_count_gpu_package"
sys.path.insert(0, str(PACKAGE_DIR))

from live_count_app import AsyncOcrWorker, PlateAggregator


class AsyncOcrWorkerTests(unittest.TestCase):
    def test_throttles_repeated_truck_tasks_by_frame_interval(self):
        worker = AsyncOcrWorker(
            reader=None,
            plates=PlateAggregator(),
            min_frame_interval=30,
            max_queue_size=2,
            read_plate_func=lambda reader, crop: "A123BC",
        )

        self.assertTrue(worker.submit("truck_1", 100, object()))
        self.assertFalse(worker.submit("truck_1", 120, object()))
        self.assertTrue(worker.submit("truck_1", 130, object()))

    def test_rejects_tasks_when_queue_is_full(self):
        worker = AsyncOcrWorker(
            reader=None,
            plates=PlateAggregator(),
            min_frame_interval=1,
            max_queue_size=1,
            read_plate_func=lambda reader, crop: "A123BC",
        )

        self.assertTrue(worker.submit("truck_1", 1, object()))
        self.assertFalse(worker.submit("truck_2", 2, object()))

    def test_background_worker_updates_plate_aggregator(self):
        plates = PlateAggregator()
        worker = AsyncOcrWorker(
            reader=object(),
            plates=plates,
            min_frame_interval=1,
            max_queue_size=2,
            read_plate_func=lambda reader, crop: "A123BC",
        )
        worker.start()
        try:
            self.assertTrue(worker.submit("truck_1", 1, object()))
            deadline = time.time() + 2
            while time.time() < deadline and plates.best_by_truck().get("truck_1") != "A123BC":
                time.sleep(0.01)
            self.assertEqual(plates.best_by_truck().get("truck_1"), "A123BC")
        finally:
            worker.stop()


if __name__ == "__main__":
    unittest.main()
