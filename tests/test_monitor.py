import unittest
from pathlib import Path
import numpy as np
from surveillance.paths import MODELS
from surveillance.monitor import (
    Confirmation, Monitor, decode, match_phones, near, prepare_detector_input,
    temporal, score,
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

    def test_video(self):
        x = temporal([np.array([i]) for i in range(5)])
        np.testing.assert_allclose(x, [2, 1])
        self.assertAlmostEqual(score(dict(weights=np.array([1, -2]), bias=0), x), .5)


if __name__ == "__main__":
    unittest.main()
