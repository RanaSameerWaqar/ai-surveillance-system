import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from surveillance.paths import MODELS
from surveillance.monitor import (
    Confirmation, Monitor, PersonTracker, decode, match_phone_tracks,
    match_phones, near, prepare_detector_input, temporal, score,
)


class Tests(unittest.TestCase):
    @unittest.skipUnless(all((MODELS / file).exists() for file in (
        "detector.onnx", "features.onnx", "fight.npz", "smoking.npz")), "models missing")
    def test_all_models(self):
        app = Monitor()
        frame = np.zeros((240, 320, 3), np.uint8)
        self.assertTrue(np.isfinite(score(app.models["smoking"], app.encoder(frame))))
        for i in range(5):
            marks, flag = app.analyze(frame, i / 4)
            self.assertEqual(marks, [])
        self.assertEqual(len(app.sequence), 5)
        self.assertTrue(np.isfinite(score(app.models["fight"], temporal(app.sequence))))

    def test_confirmation(self):
        check = Confirmation()
        box = [0, 0, 100, 100]
        self.assertFalse(check.update([box], 0))
        self.assertFalse(check.update([box], .2))
        self.assertTrue(check.update([box], .41))
        self.assertFalse(check.update([[300, 0, 100, 100]], .5))
        self.assertFalse(check.update([box], 2))

    def test_boxes(self):
        c = np.zeros((1, 169, 80))
        c[0, 20, [0, 67]] = [.9, .8]
        p, phones = decode([c, np.zeros((1, 169, 32))], 640, 480)
        self.assertEqual(len(p), 1)
        self.assertEqual(len(phones), 1)
        self.assertTrue(near(p[0], phones[0]))
        self.assertFalse(near(p[0], [0, 400, 10, 10]))

    def test_phone_letterbox_preserves_aspect_ratio(self):
        frame = np.full((200, 400, 3), [10, 20, 30], dtype=np.uint8)
        tensor, transform = prepare_detector_input(frame)
        scale_x, scale_y, pad_x, pad_y = transform

        self.assertEqual(tensor.shape, (416, 416, 3))
        self.assertAlmostEqual(scale_x, scale_y)
        self.assertEqual((pad_x, pad_y), (0, 104))
        mean = np.array([103.53, 116.28, 123.675])
        std = np.array([57.375, 57.12, 58.395])
        np.testing.assert_allclose(tensor[0, 0], -mean / std)
        np.testing.assert_allclose(tensor[pad_y+100, 100], ([30, 20, 10] - mean) / std)

    def test_phone_decode_maps_letterboxed_box_to_source(self):
        classes = np.zeros((1, 169, 80))
        classes[0, 84, 67] = .9
        distances = np.full((1, 169, 32), -20.)
        distances[0, 84].reshape(4, 8)[:, 1] = 20.
        _, phones = decode(
            [classes, distances], 400, 200,
            transform=(1.04, 1.04, 0, 104))

        self.assertEqual(len(phones), 1)
        self.assertEqual(phones[0], [168, 68, 62, 62])

    def test_letterboxed_person_box_produces_valid_smoking_crop(self):
        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        original = frame.copy()
        _, transform = prepare_detector_input(frame)
        classes = np.zeros((1, 169, 80))
        classes[0, 84, 0] = .9
        distances = np.full((1, 169, 32), -20.)
        distances[0, 84].reshape(4, 8)[:, 1] = 20.

        people, _ = decode([classes, distances], 400, 200, transform=transform)
        self.assertEqual(people, [[168, 68, 62, 62]])

        x, y, width, height = people[0]
        self.assertGreaterEqual(min(width, height), 48)
        crop = frame[y:y+int(.65*height), x:x+width]
        self.assertEqual(crop.shape, (40, 62, 3))
        np.testing.assert_array_equal(frame, original)

    def test_phone_is_matched_to_nearest_eligible_person(self):
        people = [[0, 0, 100, 200], [60, 0, 100, 200]]
        phone = [80, 80, 10, 20]

        self.assertEqual(match_phones(people, [phone]), {tuple(people[1])})
        self.assertEqual(match_phones(people, [[300, 300, 10, 10]]), set())

    def test_person_tracker_keeps_ids_stable(self):
        tracker = PersonTracker()

        first = tracker.update([[0, 0, 40, 100]], 0)
        next_frame = tracker.update([[4, 2, 40, 100]], .1)

        self.assertEqual(first, [1])
        self.assertEqual(next_frame, first)

    def test_person_tracker_matches_multiple_people_one_to_one(self):
        tracker = PersonTracker()
        first = tracker.update(
            [[0, 0, 40, 100], [200, 0, 40, 100]], 0
        )

        next_frame = tracker.update(
            [[195, 0, 40, 100], [5, 0, 40, 100]], .1
        )

        self.assertEqual(first, [1, 2])
        self.assertEqual(next_frame, [2, 1])
        self.assertEqual(len(set(next_frame)), 2)

    def test_person_tracker_retains_id_across_missed_detection(self):
        tracker = PersonTracker(max_age=.6)
        first = tracker.update([[0, 0, 40, 100]], 0)

        self.assertEqual(tracker.update([], .2), [])
        self.assertEqual(tracker.update([[5, 0, 40, 100]], .4), first)

    def test_person_tracker_expires_after_max_age(self):
        tracker = PersonTracker(max_age=.5)
        first = tracker.update([[0, 0, 40, 100]], 0)

        tracker.update([], .51)
        next_frame = tracker.update([[0, 0, 40, 100]], .52)

        self.assertEqual(first, [1])
        self.assertEqual(next_frame, [2])

    @patch("surveillance.monitor.cv2.dnn.readNet")
    def test_monitor_tracker_state_is_isolated(self, _read_net):
        first = Monitor()
        second = Monitor()

        first.person_tracker.update([[0, 0, 40, 100]], 0)

        self.assertEqual(second.person_tracker.tracks, {})
        self.assertEqual(second.person_tracker.update([[0, 0, 40, 100]], 0), [1])

    @patch("surveillance.monitor.cv2.dnn.readNet")
    def test_analyze_preserves_phone_alerts_and_return_shape(self, _read_net):
        monitor = Monitor()
        person = [0, 0, 100, 200]
        phone = [40, 50, 10, 10]
        frame = np.zeros((240, 320, 3), np.uint8)
        with patch.object(monitor, "detect", return_value=([person], [phone])):
            first = monitor.analyze(frame, 0)
            monitor.analyze(frame, .2)
            confirmed = monitor.analyze(frame, .41)

        self.assertEqual(first, ([(phone, "phone"), (person, "phone nearby")], False))
        self.assertEqual(
            confirmed,
            ([(phone, "phone"), (person, "possible phone use")], False),
        )

    def test_phone_is_associated_with_current_person_track(self):
        people = [[0, 0, 100, 200], [60, 0, 100, 200]]
        phones = [[120, 80, 10, 20]]

        self.assertEqual(match_phone_tracks(people, phones, [11, 12]), {0: 12})

    def test_ambiguous_phone_is_left_unassigned(self):
        people = [[0, 0, 100, 200], [20, 0, 100, 200]]
        phones = [[55, 80, 10, 20]]

        self.assertEqual(match_phone_tracks(people, phones, [11, 12]), {})

    def test_phone_is_not_assigned_without_a_current_track_id(self):
        people = [[0, 0, 100, 200]]
        phones = [[40, 80, 10, 20]]

        self.assertEqual(match_phone_tracks(people, phones, [None]), {})
        self.assertEqual(match_phone_tracks([], phones, []), {})

    def test_video(self):
        x = temporal([np.array([i]) for i in range(5)])
        np.testing.assert_allclose(x, [2, 1])
        self.assertAlmostEqual(score(dict(weights=np.array([1, -2]), bias=0), x), .5)


if __name__ == "__main__":
    unittest.main()
