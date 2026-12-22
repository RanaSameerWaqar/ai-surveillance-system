# Define repeatable regression checks.
import unittest
# Use vectorized image and model calculations.
import numpy as np
# Use OpenCV image and video operations.
import cv2
# Resolve assets from the project root.
from surveillance.paths import MODELS, DATA
# Check phone candidate selection.
from surveillance.phone import choose
# Use the deployed monitor interface.
from surveillance.monitor import Monitor


# Validate the fallback verifier.
class PhoneTests(unittest.TestCase):
    # Check acceptance, rejection and empty inputs.
    def test_threshold_and_selection(self):
        # Use one predictable model coefficient.
        model = dict(weights=np.ones(1), bias=0, threshold=1)
        # Supply two phone proposals.
        boxes = [[2, 2, 30, 20], [50, 20, 15, 10]]
        # Reject both low scores.
        self.assertEqual(choose(model, np.array([[0], [.2]]), boxes), [])
        # Return only the strongest passing patch.
        self.assertEqual(choose(model, np.array([[1], [2]]), boxes), [boxes[1]])
        # Avoid indexing empty features.
        self.assertEqual(choose(model, [], []), [])

    # Check real photos when models are installed.
    @unittest.skipUnless(all((MODELS / f).exists() for f in
        ("phone.npz", "detector.onnx", "features.onnx")), "Missing model files")
    def test_handheld_phone_and_group(self):
        # Load the deployed inference path.
        app = Monitor()
        # Cover handheld, standalone and absent phones.
        for stem, expected in [("1512428559087-560fa5ceab42", True),
                               ("1512941937669-90a1b58e7e9c", True),
                               ("1529156069898-49953e39b3ac", False)]:
            # Read each regression photo.
            frame = cv2.imread(str(DATA / "evaluation" / (stem + ".jpg")))
            people, phones = app.detect(frame)
            # Compare phone presence with the expected label.
            self.assertEqual(bool(phones), expected)
            # A cropped torso is a person even when pose landmarks are hidden.
            if stem == "1512428559087-560fa5ceab42" and app.aux:
                self.assertTrue(people)
        # Live CCTV and webcam must keep the same pretrained person and phone boxes.
        frame = cv2.imread(str(DATA / "evaluation" / "1512428559087-560fa5ceab42.jpg"))
        for live, webcam in ((True, False), (True, True)):
            monitor = Monitor(live=live, webcam=webcam)
            people, phones = monitor.detect(frame)
            self.assertTrue(people)
            self.assertTrue(phones)
            marks, _ = monitor.analyze(frame, 0.0)
            labels = {label for _, label in marks}
            self.assertIn("phone", labels)
            self.assertTrue(any(label != "phone" for label in labels))
            self.assertNotIn("possible phone use", labels)


class PhoneSceneTest(unittest.TestCase):
    # Check a real close-up when weights are installed.
    @unittest.skipUnless(all((MODELS / f).exists() for f in
        ("yolo11n.onnx","yolo11n-pose.onnx","detector.onnx","features.onnx")), "models missing")
    def test_phone_alone_is_not_a_person(self):
        # Use a photo containing only a phone.
        photo = DATA/"evaluation"/"1512941937669-90a1b58e7e9c.jpg"
        # Run the full detector pair.
        people,phones = Monitor().detect(cv2.imread(str(photo)))
        # Require a visible phone detection.
        self.assertTrue(phones)
        # Ensure the device does not become a person.
        self.assertFalse(people)
