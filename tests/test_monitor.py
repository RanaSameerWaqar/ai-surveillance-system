import unittest
from pathlib import Path
import numpy as np
from surveillance.paths import MODELS
from surveillance.monitor import Confirmation, Monitor, decode, near, temporal, score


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

    def test_video(self):
        x = temporal([np.array([i]) for i in range(5)])
        np.testing.assert_allclose(x, [2, 1])
        self.assertAlmostEqual(score(dict(weights=np.array([1, -2]), bias=0), x), .5)


if __name__ == "__main__":
    unittest.main()
