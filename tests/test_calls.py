# Define repeatable regression checks.
import unittest
# Replace external dependencies during controlled tests.
from unittest.mock import patch

# Use OpenCV image and video operations.
import cv2
# Use vectorized image and model calculations.
import numpy as np

# Exercise pose and gesture history.
from surveillance.calls import CallHistory, hand_at_ear
# Use the deployed monitor interface.
from surveillance.monitor import Monitor
# Resolve assets from the project root.
from surveillance.paths import DATA, MODELS


# Cover ear geometry and gesture history.
class CallTests(unittest.TestCase):
    # Compare ear and torso positions.
    def test_ear_requires_device_near_head(self):
        # Allocate 17 landmark triplets.
        points = np.zeros((17,3))
        # Set a known head and wrist pose.
        points[[0,3,5,6,9]] = [[100,60,1], [125,60,1], [150,120,1],
                                [50,120,1], [125,90,1]]
        # Accept the near-ear phone.
        self.assertTrue(hand_at_ear(points, [118,45,18,35]))
        # Reject the low device.
        self.assertFalse(hand_at_ear(points, [120,155,18,35]))

    # Keep history specific to the observed track.
    def test_raise_stays_with_same_track(self):
        # Start without prior observations.
        h = CallHistory()
        # Describe lower, ear and hand-only cues.
        low, ear, hand = (True,False,False), (False,True,False), (False,False,True)
        # Only track one begins with a low phone.
        h.update(0, {1: low})
        # Introduce three different gesture histories.
        h.update(.3, {1: ear, 2: ear, 3: hand})
        # Expect different labels for the same final pose.
        self.assertEqual(h.update(.6, {1: ear, 2: ear, 3: hand}),
                         {1: "possible phone raised to ear", 2: "possible phone at ear",
                          3: "hand near ear"})
        # Check expiry of previous evidence.
        self.assertEqual(h.update(3, {1: hand}), {1:"hand near ear"})

    # Allow a brief occlusion during a raise.
    def test_occlusion_after_raise(self):
        # Reset history before the sequence.
        h = CallHistory()
        # Record the starting device.
        h.update(0, {1:(True,False,False)})
        # Simulate an occluded phone.
        h.update(.2, {1:(False,False,True)})
        # Confirm a plausible raise.
        self.assertEqual(h.update(.5, {1:(False,False,True)})[1],
                         "possible phone raised to ear")
        # Expire old device evidence.
        self.assertEqual(h.update(2.1, {1:(False,False,True)})[1], "hand near ear")

    # Test the complete alert path with synthetic landmarks.
    @patch("surveillance.monitor.cv2.dnn.readNet")
    def test_monitor_raised_phone(self, _):
        # Initialize isolated tracker state.
        m = Monitor()
        # Disable unrelated classifiers.
        m.models.clear()
        # Provide an empty camera buffer.
        frame = np.zeros((240,200,3),np.uint8)
        # Use a fixed person extent.
        person = [0,0,200,240]
        # Initialize missing landmarks.
        points = np.zeros((17,3))
        # Place the nose, ear, shoulders and wrist.
        points[[0,3,5,6,9]] = [[100,60,1],[125,60,1],[150,120,1],
                                [50,120,1],[125,90,1]]
        # Move the device through three observations.
        for t, box in [(0,[100,145,18,35]), (.3,[118,45,18,35]), (.6,[118,45,18,35])]:
            # Reset the per-frame associations.
            m.ear_links, m.low, m.raised = {}, set(), set()
            # Supply a duplicated person at the phone position.
            detections = m.combine([person,box], [], [(box,.9)], [(person,points)])
            # Keep only the true body and device.
            self.assertEqual(detections, ([person],[box]))
            # Bypass actual network inference.
            with patch.object(m, "detect", return_value=detections):
                # Feed the tracked detection into alert analysis.
                marks, _ = m.analyze(frame,t)
        # Check the final gesture label.
        self.assertIn((person, "possible phone raised to ear"), marks)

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
