import sys
import unittest
from pathlib import Path

import numpy as np


PACKAGE_DIR = Path(__file__).resolve().parents[1] / "live_count_gpu_package"
sys.path.insert(0, str(PACKAGE_DIR))

from live_count_app import plate_crop_variants, read_plate_text
from live_count_app import PlateAggregator


class FakeReader:
    def __init__(self):
        self.calls = 0

    def readtext(self, crop, detail, paragraph, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return [([], "O2", 0.2)]
        return [([], "A123BC", 0.9)]


class FallbackReader:
    def __init__(self):
        self.allowlists = []

    def readtext(self, crop, detail, paragraph, **kwargs):
        allowlist = kwargs.get("allowlist")
        self.allowlists.append(allowlist)
        if allowlist is None:
            return [([], "4776", 0.8)]
        return []


class LiveOcrTests(unittest.TestCase):
    def test_plate_crop_variants_upscale_small_crop(self):
        crop = np.zeros((20, 40, 3), dtype=np.uint8)

        variants = plate_crop_variants(crop)

        self.assertGreaterEqual(len(variants), 2)
        self.assertGreaterEqual(variants[0].shape[0], 80)
        self.assertGreaterEqual(variants[0].shape[1], 160)

    def test_read_plate_text_uses_best_confidence_across_variants(self):
        reader = FakeReader()
        crop = np.zeros((20, 40, 3), dtype=np.uint8)

        self.assertEqual(read_plate_text(reader, crop), "A123BC")
        self.assertGreater(reader.calls, 1)

    def test_read_plate_text_falls_back_without_allowlist(self):
        reader = FallbackReader()
        crop = np.zeros((20, 40, 3), dtype=np.uint8)

        self.assertEqual(read_plate_text(reader, crop), "4776")
        self.assertIn(None, reader.allowlists)

    def test_plate_aggregator_ignores_short_noise(self):
        plates = PlateAggregator(min_text_length=4)

        plates.add("truck_1", "05")
        plates.add("truck_1", "4776")

        self.assertEqual(plates.best_by_truck(), {"truck_1": "4776"})

    def test_plate_aggregator_prefers_stable_long_high_confidence_text(self):
        plates = PlateAggregator(min_text_length=4)

        plates.add("truck_1", "4776", confidence=0.95)
        plates.add("truck_1", "A4776BC", confidence=0.65)
        plates.add("truck_1", "A4776BC", confidence=0.7)

        self.assertEqual(plates.best_by_truck(), {"truck_1": "A4776BC"})


if __name__ == "__main__":
    unittest.main()
