import unittest

from analyze_videos import aggregate_ocr_results, normalize_plate_text


class OcrPostprocessTests(unittest.TestCase):
    def test_normalizes_plate_text_to_uppercase_alnum(self):
        self.assertEqual(normalize_plate_text(" fe ttl-12 "), "FETTL12")
        self.assertEqual(normalize_plate_text("sl."), "SL")

    def test_aggregates_by_frequency_then_average_confidence(self):
        rows = [
            {"text": "FETTL", "ocr_confidence": 0.60},
            {"text": "JETL", "ocr_confidence": 0.95},
            {"text": "FETTL", "ocr_confidence": 0.70},
        ]

        result = aggregate_ocr_results(rows)

        self.assertEqual(result[0]["text"], "FETTL")
        self.assertEqual(result[0]["count"], 2)
        self.assertAlmostEqual(result[0]["average_confidence"], 0.65)


if __name__ == "__main__":
    unittest.main()
