import unittest

from fridge_counter import Box, FridgeZoneCounter, MultiZoneFridgeCounter


class FridgeZoneCounterTests(unittest.TestCase):
    def test_counts_track_when_it_first_enters_zone_from_outside(self):
        counter = FridgeZoneCounter()
        zone = Box(100, 100, 200, 200)

        self.assertFalse(counter.update_track(1, Box(10, 120, 60, 180), zone, frame_index=0))
        self.assertTrue(counter.update_track(1, Box(120, 120, 180, 180), zone, frame_index=1))
        self.assertFalse(counter.update_track(1, Box(130, 130, 190, 190), zone, frame_index=2))

        self.assertEqual(counter.count, 1)
        self.assertEqual(counter.counted_track_ids, {1})

    def test_does_not_count_when_only_center_is_inside_zone(self):
        counter = FridgeZoneCounter()
        zone = Box(100, 100, 200, 200)

        self.assertFalse(counter.update_track(2, Box(10, 120, 60, 180), zone, frame_index=0))
        self.assertFalse(counter.update_track(2, Box(80, 120, 180, 180), zone, frame_index=1))
        self.assertTrue(counter.update_track(2, Box(110, 120, 180, 180), zone, frame_index=2))

        self.assertEqual(counter.count, 1)

    def test_does_not_count_track_first_seen_inside_zone(self):
        counter = FridgeZoneCounter()
        zone = Box(100, 100, 200, 200)

        self.assertFalse(counter.update_track(7, Box(120, 120, 180, 180), zone, frame_index=0))
        self.assertFalse(counter.update_track(7, Box(130, 130, 190, 190), zone, frame_index=1))

        self.assertEqual(counter.count, 0)
        self.assertEqual(counter.ignored_track_ids, {7})


class MultiZoneFridgeCounterTests(unittest.TestCase):
    def test_counts_track_for_zone_it_enters_from_outside(self):
        counter = MultiZoneFridgeCounter()
        zones = [
            ("truck_1", Box(100, 100, 200, 200)),
            ("truck_2", Box(300, 100, 400, 200)),
        ]

        self.assertIsNone(counter.update_track(10, Box(10, 120, 60, 180), zones, frame_index=0))
        event = counter.update_track(10, Box(320, 120, 360, 180), zones, frame_index=1)

        self.assertIsNotNone(event)
        self.assertEqual(event.zone_id, "truck_2")
        self.assertEqual(counter.counts_by_zone, {"truck_1": 0, "truck_2": 1})

    def test_multizone_requires_full_box_inside_zone(self):
        counter = MultiZoneFridgeCounter()
        zones = [
            ("truck_1", Box(100, 100, 200, 200)),
            ("truck_2", Box(300, 100, 400, 200)),
        ]

        self.assertIsNone(counter.update_track(12, Box(250, 120, 290, 180), zones, frame_index=0))
        self.assertIsNone(counter.update_track(12, Box(280, 120, 360, 180), zones, frame_index=1))
        event = counter.update_track(12, Box(310, 120, 360, 180), zones, frame_index=2)

        self.assertIsNotNone(event)
        self.assertEqual(event.zone_id, "truck_2")
        self.assertEqual(counter.counts_by_zone, {"truck_1": 0, "truck_2": 1})

    def test_suppresses_nearby_duplicate_event_with_new_track_id(self):
        counter = MultiZoneFridgeCounter(duplicate_window_frames=300, duplicate_center_distance=160)
        zones = [
            ("truck_1", Box(100, 100, 250, 250)),
        ]

        self.assertIsNone(counter.update_track(20, Box(10, 120, 80, 220), zones, frame_index=0))
        first_event = counter.update_track(20, Box(120, 120, 180, 220), zones, frame_index=100)
        self.assertIsNotNone(first_event)

        self.assertIsNone(counter.update_track(21, Box(10, 130, 80, 230), zones, frame_index=250))
        duplicate_event = counter.update_track(21, Box(135, 130, 195, 230), zones, frame_index=320)

        self.assertIsNone(duplicate_event)
        self.assertEqual(counter.counts_by_zone, {"truck_1": 1})

    def test_does_not_count_track_first_seen_inside_any_zone(self):
        counter = MultiZoneFridgeCounter()
        zones = [
            ("truck_1", Box(100, 100, 200, 200)),
            ("truck_2", Box(300, 100, 400, 200)),
        ]

        self.assertIsNone(counter.update_track(11, Box(320, 120, 360, 180), zones, frame_index=0))
        self.assertIsNone(counter.update_track(11, Box(330, 120, 370, 180), zones, frame_index=1))

        self.assertEqual(counter.counts_by_zone, {"truck_1": 0, "truck_2": 0})
        self.assertEqual(counter.ignored_track_ids, {11})


if __name__ == "__main__":
    unittest.main()
