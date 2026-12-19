# Define repeatable regression checks.
import unittest
# Build portable filesystem paths.
from pathlib import Path
import tempfile
import cv2
# Replace external dependencies during controlled tests.
from unittest.mock import Mock, patch
# Use vectorized image and model calculations.
import numpy as np
# Resolve assets from the project root.
from surveillance.paths import MODELS
# Use the deployed monitor interface.
from surveillance.monitor import (
    Confirmation, Monitor, PersonTracker, decode, match_phone_tracks,
    match_phones, near, verified_pose_people, prepare_detector_input, temporal, score,
)


# Verify inference, tracking and temporal behavior.
class Tests(unittest.TestCase):
    # Exercise installed models together.
    @unittest.skipUnless(all((MODELS / file).exists() for file in (
        "detector.onnx", "features.onnx", "fight.npz", "smoking.npz")), "models missing")
    def test_all_models(self):
        # Load available model weights.
        app = Monitor()
        # Use a frame with no objects.
        frame = np.zeros((240, 320, 3), np.uint8)
        # Check smoking produces a finite score.
        self.assertTrue(np.isfinite(score(app.models["smoking"], app.encoder(frame))))
        # Fill the five-frame window.
        for i in range(5):
            # Advance the simulated clock.
            marks, flag = app.analyze(frame, i / 4)
            # Expect no visible detections.
            self.assertEqual(marks, [])
        # Confirm the temporal window is full.
        self.assertEqual(len(app.sequence), 5)
        # Check the scene score is finite.
        self.assertTrue(np.isfinite(score(app.models["fight"], temporal(app.sequence))))

    # Reject brief or disconnected alerts.
    def test_confirmation(self):
        # Create an empty confirmation state.
        check = Confirmation()
        # Use a stationary target.
        box = [0, 0, 100, 100]
        # Require more than one observation.
        self.assertFalse(check.update([box], 0))
        # Require enough elapsed time.
        self.assertFalse(check.update([box], .2))
        # Confirm the third persistent observation.
        self.assertTrue(check.update([box], .41))
        # Reject a sudden position change.
        self.assertFalse(check.update([[300, 0, 100, 100]], .5))
        # Reject a stale streak.
        self.assertFalse(check.update([box], 2))

    def test_fallback_person_requires_repeated_matching_observations(self):
        with patch("surveillance.monitor.cv2.dnn.readNet"):
            monitor = Monitor()
        monitor.pose_net = None
        monitor.models.clear()
        frame = np.zeros((240,320,3),np.uint8)
        person = [0,0,100,200]

        with patch.object(monitor,"detect",return_value=([person],[])):
            self.assertEqual(monitor.analyze(frame,0)[0],[])
            self.assertEqual(monitor.analyze(frame,.2)[0],[])
            confirmed = monitor.analyze(frame,.41)
        self.assertEqual(confirmed,( [(person,"person")], False ))

    def test_fallback_single_frame_and_intermittent_false_positives_are_rejected(self):
        with patch("surveillance.monitor.cv2.dnn.readNet"):
            monitor = Monitor()
        monitor.pose_net = None
        monitor.models.clear()
        frame = np.zeros((240,320,3),np.uint8)
        person = [0,0,100,200]

        with patch.object(monitor,"detect",return_value=([person],[])):
            self.assertEqual(monitor.analyze(frame,0)[0],[])
        with patch.object(monitor,"detect",return_value=([],[])):
            self.assertEqual(monitor.analyze(frame,.2)[0],[])

        intermittent = [[0,0,100,200],[300,0,100,200],[0,0,100,200]]
        with patch.object(monitor,"detect",return_value=([intermittent[0]],[])):
            self.assertEqual(monitor.analyze(frame,1)[0],[])
        with patch.object(monitor,"detect",return_value=([intermittent[1]],[])):
            self.assertEqual(monitor.analyze(frame,1.2)[0],[])
        with patch.object(monitor,"detect",return_value=([intermittent[2]],[])):
            self.assertEqual(monitor.analyze(frame,1.41)[0],[])

    def test_pose_verified_person_is_not_delayed_by_fallback_confirmation(self):
        with patch("surveillance.monitor.cv2.dnn.readNet"):
            monitor = Monitor()
        monitor.pose_net = object()
        monitor.models.clear()
        frame = np.zeros((240,320,3),np.uint8)
        person = [0,0,100,200]

        with patch.object(monitor,"detect",return_value=([person],[])):
            marks, fight = monitor.analyze(frame,0)
        self.assertEqual(marks,[(person,"person")])
        self.assertFalse(fight)

    # Check separate class suppression.
    def test_boxes(self):
        # Allocate a small COCO output grid.
        c = np.zeros((1, 169, 80))
        # Activate both classes at one location.
        c[0, 20, [0, 67]] = [.9, .8]
        # Decode at camera resolution.
        p, phones = decode([c, np.zeros((1, 169, 32))], 640, 480)
        # Retain one body.
        self.assertEqual(len(p), 1)
        # Retain one phone.
        self.assertEqual(len(phones), 1)
        # Check their spatial association.
        self.assertTrue(near(p[0], phones[0]))
        # Exclude a distant phone.
        self.assertFalse(near(p[0], [0, 400, 10, 10]))

    # Test preprocessing on a wide frame.
    def test_phone_letterbox_preserves_aspect_ratio(self):
        # Choose distinct channel values.
        frame = np.full((200, 400, 3), [10, 20, 30], dtype=np.uint8)
        # Prepare the network tensor.
        tensor, transform = prepare_detector_input(frame)
        # Read back the resize geometry.
        scale_x, scale_y, pad_x, pad_y = transform

        # Check network dimensions.
        self.assertEqual(tensor.shape, (416, 416, 3))
        # Ensure the source was not stretched.
        self.assertAlmostEqual(scale_x, scale_y)
        # Check centered vertical padding.
        self.assertEqual((pad_x, pad_y), (0, 104))
        # Specify reference channel means.
        mean = np.array([103.53, 116.28, 123.675])
        # Specify reference deviations.
        std = np.array([57.375, 57.12, 58.395])
        # Check normalized black padding.
        np.testing.assert_allclose(tensor[0, 0], -mean / std)
        # Check RGB channel order inside the image.
        np.testing.assert_allclose(tensor[pad_y+100, 100], ([30, 20, 10] - mean) / std)

    # Test inverse mapping after padding.
    def test_phone_decode_maps_letterboxed_box_to_source(self):
        # Create synthetic class scores.
        classes = np.zeros((1, 169, 80))
        # Place a phone at the center.
        classes[0, 84, 67] = .9
        # Suppress unused distance bins.
        distances = np.full((1, 169, 32), -20.)
        # Set all edges one stride away.
        distances[0, 84].reshape(4, 8)[:, 1] = 20.
        # Map back to the wide source.
        _, phones = decode(
            [classes, distances], 400, 200,
            transform=(1.04, 1.04, 0, 104))

        # Require one retained candidate.
        self.assertEqual(len(phones), 1)
        # Check original pixel coordinates.
        self.assertEqual(phones[0], [168, 68, 62, 62])

    # Verify a recovered body can be cropped.
    def test_letterboxed_person_box_produces_valid_smoking_crop(self):
        # Use a wide camera image.
        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        # Preserve reference pixels.
        original = frame.copy()
        # Obtain real letterbox parameters.
        _, transform = prepare_detector_input(frame)
        # Prepare synthetic object scores.
        classes = np.zeros((1, 169, 80))
        # Activate the central person anchor.
        classes[0, 84, 0] = .9
        # Prepare edge distributions.
        distances = np.full((1, 169, 32), -20.)
        # Select equal edge distances.
        distances[0, 84].reshape(4, 8)[:, 1] = 20.

        # Recover a source-resolution person.
        people, _ = decode([classes, distances], 400, 200, transform=transform)
        # Check the body matches the expected box.
        self.assertEqual(people, [[168, 68, 62, 62]])

        # Unpack the person rectangle.
        x, y, width, height = people[0]
        # Check the minimum classifier size.
        self.assertGreaterEqual(min(width, height), 48)
        # Replicate the upper-body crop.
        crop = frame[y:y+int(.65*height), x:x+width]
        # Verify the expected crop dimensions.
        self.assertEqual(crop.shape, (40, 62, 3))
        # Ensure preprocessing left source pixels intact.
        np.testing.assert_array_equal(frame, original)

    # Test proximity ranking with overlapping people.
    def test_phone_is_matched_to_nearest_eligible_person(self):
        # Place two plausible owners.
        people = [[0, 0, 100, 200], [60, 0, 100, 200]]
        # Put a phone closer to the second torso.
        phone = [80, 80, 10, 20]

        # Select the closer person.
        self.assertEqual(match_phones(people, [phone]), {tuple(people[1])})
        # Reject an isolated device.
        self.assertEqual(match_phones(people, [[300, 300, 10, 10]]), set())

    # Follow small movements.
    def test_person_tracker_keeps_ids_stable(self):
        # Start a new tracking session.
        tracker = PersonTracker()

        # Register a new person.
        first = tracker.update([[0, 0, 40, 100]], 0)
        # Shift the box slightly.
        next_frame = tracker.update([[4, 2, 40, 100]], .1)

        # Allocate the initial ID.
        self.assertEqual(first, [1])
        # Preserve the ID after movement.
        self.assertEqual(next_frame, first)

    # Verify assignments when detector order changes.
    def test_person_tracker_matches_multiple_people_one_to_one(self):
        # Initialize independent state.
        tracker = PersonTracker()
        # Start with separated people.
        first = tracker.update(
            [[0, 0, 40, 100], [200, 0, 40, 100]], 0
        )

        # Reverse their detection order.
        next_frame = tracker.update(
            [[195, 0, 40, 100], [5, 0, 40, 100]], .1
        )

        # Check the initial pairing.
        self.assertEqual(first, [1, 2])
        # Match people by position.
        self.assertEqual(next_frame, [2, 1])
        # Require one ID per person.
        self.assertEqual(len(set(next_frame)), 2)

    # Bridge a short detection gap.
    def test_person_tracker_retains_id_across_missed_detection(self):
        # Configure a known timeout.
        tracker = PersonTracker(max_age=.6)
        # Record a visible person.
        first = tracker.update([[0, 0, 40, 100]], 0)

        # Output no IDs during the gap.
        self.assertEqual(tracker.update([], .2), [])
        # Restore the track before expiry.
        self.assertEqual(tracker.update([[5, 0, 40, 100]], .4), first)

    # Retire stale identities.
    def test_person_tracker_expires_after_max_age(self):
        # Set a short lifetime.
        tracker = PersonTracker(max_age=.5)
        # Create the original track.
        first = tracker.update([[0, 0, 40, 100]], 0)

        # Advance past the configured timeout.
        tracker.update([], .51)
        # Reintroduce a person nearby.
        next_frame = tracker.update([[0, 0, 40, 100]], .52)

        # Verify original numbering.
        self.assertEqual(first, [1])
        # Expect a new ID after expiry.
        self.assertEqual(next_frame, [2])

    # Check session independence without network inference.
    @patch("surveillance.monitor.cv2.dnn.readNet")
    def test_monitor_tracker_state_is_isolated(self, _read_net):
        # Create the first session.
        first = Monitor()
        # Create a separate monitor.
        second = Monitor()

        # Add a track only to the first.
        first.person_tracker.update([[0, 0, 40, 100]], 0)

        # Ensure the other history stays empty.
        self.assertEqual(second.person_tracker.tracks, {})
        # Restart numbering for a new session.
        self.assertEqual(second.person_tracker.update([[0, 0, 40, 100]], 0), [1])

    # Preserve the public alert result shape.
    @patch("surveillance.monitor.cv2.dnn.readNet")
    def test_analyze_preserves_phone_alerts_and_return_shape(self, _read_net):
        # Build a monitor with mocked weights.
        monitor = Monitor()
        # The mocked network cannot produce features for optional classifiers.
        monitor.models.clear()
        # Place a stationary person.
        person = [0, 0, 100, 200]
        # Place a device inside the upper body.
        phone = [40, 50, 10, 10]
        # Provide an empty image buffer.
        frame = np.zeros((240, 320, 3), np.uint8)
        points = np.zeros((17,3),np.float32)
        points[5:7] = [(30,40,1),(70,40,1)]
        points[7] = (40,100,1)
        points[9] = (45,62,1)
        monitor.poses = {tuple(person): points}
        # Supply stable detections across frames.
        with patch.object(monitor, "detect", return_value=([person], [phone])):
            # Wait for repeated grip evidence.
            first = monitor.analyze(frame, 0)
            # Extend the streak.
            monitor.analyze(frame, .2)
            # Cross the confirmation interval.
            confirmed = monitor.analyze(frame, .41)

        # A single device sighting does not label a person.
        self.assertEqual(first, ([(phone, "phone"), (person, "person")], False))
        # Verify the sustained phone alert.
        self.assertEqual(
            confirmed,
            ([(phone, "phone"), (person, "possible phone use")], False),
        )

    # Connect a device to the correct track ID.
    def test_phone_is_associated_with_current_person_track(self):
        # Create two partially overlapping bodies.
        people = [[0, 0, 100, 200], [60, 0, 100, 200]]
        # Place the phone within the second body.
        phones = [[120, 80, 10, 20]]

        # Check stable ID assignment.
        self.assertEqual(match_phone_tracks(people, phones, [11, 12]), {0: 12})

    # Test equal ownership likelihood.
    def test_ambiguous_phone_is_left_unassigned(self):
        # Create two nearby torso centers.
        people = [[0, 0, 100, 200], [20, 0, 100, 200]]
        # Center the device between them.
        phones = [[55, 80, 10, 20]]

        # Leave the ambiguous phone unassigned.
        self.assertEqual(match_phone_tracks(people, phones, [11, 12]), {})

    # Require a valid current track.
    def test_phone_is_not_assigned_without_a_current_track_id(self):
        # Provide one body.
        people = [[0, 0, 100, 200]]
        # Place a phone nearby.
        phones = [[40, 80, 10, 20]]

        # Ignore missing track identifiers.
        self.assertEqual(match_phone_tracks(people, phones, [None]), {})
        # Handle no visible people.
        self.assertEqual(match_phone_tracks([], phones, []), {})

    def _fallback_pose(self, seated=False, chair=False):
        points = np.zeros((17,3),np.float32)
        points[:11,2] = .95
        points[:5,:2] = (50,30)
        points[5:7,:2] = [(30,70),(70,70)]
        points[7:11,:2] = [(40,110),(60,110),(40,130),(60,130)]
        if seated or chair:
            points[11:13,:2] = [(40,120),(60,120)]
            points[11:13,2] = .95
        if chair:
            points[:5,1] = 90
        return points

    def test_fallback_accepts_genuine_standing_person(self):
        box = [0,0,100,200]
        points = self._fallback_pose()
        points[11:13,:2] = [(40,140),(60,140)]
        points[11:13,2] = .95
        self.assertEqual(verified_pose_people([(box,points)]),[box])

    def test_fallback_genuine_pose_detection_is_not_duplicate(self):
        box = [0,0,100,200]
        points = self._fallback_pose(seated=True)
        self.assertEqual(
            verified_pose_people([(box,points)]),
            [box],
        )

    def test_fallback_accepts_genuine_seated_person(self):
        box = [0,0,100,200]
        points = self._fallback_pose(seated=True)
        self.assertEqual(verified_pose_people([(box,points)]),[box])

    def test_fallback_rejects_chair_like_unverified_pose(self):
        box = [0,0,100,200]
        points = self._fallback_pose(chair=True)
        self.assertEqual(verified_pose_people([(box,points)]),[])

    def test_fallback_preserves_verified_pose_without_nanodet_match(self):
        pose = ([0,0,100,200],self._fallback_pose(seated=True))
        self.assertEqual(
            verified_pose_people([pose]),
            [[0,0,100,200]],
        )

    def test_fallback_pose_deduplication_threshold(self):
        first = ([0,0,100,200],self._fallback_pose(seated=True))
        partial = ([10,0,90,200],self._fallback_pose(seated=True))
        self.assertEqual(
            verified_pose_people([first,partial]),
            [[0,0,100,200]],
        )
        separated_pose = self._fallback_pose(seated=True)
        separated_pose[:,0] += 200
        separated = ([200,0,100,200],separated_pose)
        self.assertEqual(
            verified_pose_people([first,separated]),
            [[0,0,100,200],[200,0,100,200]],
        )

    def test_fallback_multiple_people_and_duplicate_boxes(self):
        standing = ([0,0,100,200],self._fallback_pose())
        standing[1][11:13,:2] = [(40,140),(60,140)]
        standing[1][11:13,2] = .95
        second_box = [120,10,100,190]
        points = self._fallback_pose(seated=True)
        points[:,0] += 120
        second = (second_box,points)
        self.assertEqual(
            verified_pose_people([standing,second]),
            [[0,0,100,200],[120,10,100,190]],
        )

    def test_missing_pose_model_preserves_nanodet_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("surveillance.monitor.MODELS", Path(directory)):
                with patch("surveillance.monitor.cv2.dnn.readNet", return_value=Mock()):
                    monitor = Monitor()
            frame = np.zeros((200,200,3),np.uint8)
            monitor.detector = Mock()
            monitor.detector.forward.return_value = []
            monitor.detector.getUnconnectedOutLayersNames.return_value = []
            monitor.phone_model = None
            with patch("surveillance.monitor.decode",
                       return_value=([[10,10,80,180]],[])):
                people,phones = monitor.detect(frame)
        self.assertEqual(people,[[10,10,80,180]])
        self.assertEqual(phones,[])

    def test_pose_loading_failure_uses_nanodet_fallback(self):
        def read_net(path):
            if str(path).endswith("yolo11n-pose.onnx"):
                raise cv2.error("pose load failed")
            return Mock()
        with patch("surveillance.monitor.cv2.dnn.readNet", side_effect=read_net):
            monitor = Monitor()
        self.assertIsNone(monitor.pose_net)
        self.assertIsNone(monitor.aux)

    def test_pose_model_loads_independently_without_auxiliary_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            models = Path(directory)
            (models/"yolo11n-pose.onnx").touch()
            with patch("surveillance.monitor.MODELS", models), \
                 patch("surveillance.monitor.cv2.dnn.readNet", return_value=Mock()):
                monitor = Monitor()
        self.assertIsNotNone(monitor.pose_net)
        self.assertIsNone(monitor.aux)

    def test_pose_inference_failure_rejects_nanodet_boxes(self):
        with patch("surveillance.monitor.cv2.dnn.readNet", return_value=Mock()):
            monitor = Monitor()
        monitor.aux = None
        monitor.pose_net = Mock()
        monitor.phone_model = None
        monitor.detector = Mock()
        monitor.detector.forward.return_value = []
        monitor.detector.getUnconnectedOutLayersNames.return_value = []
        frame = np.zeros((200,200,3),np.uint8)
        with patch("surveillance.phone.blob", return_value=(None,(0,0,1,200,200))), \
             patch("surveillance.phone.infer", side_effect=RuntimeError("pose failed")), \
             patch("surveillance.monitor.decode",
                   return_value=([[10,10,80,180]],[])):
            people,phones = monitor.detect(frame)
        self.assertEqual(people,[])
        self.assertEqual(phones,[])

    # Test temporal feature aggregation.
    def test_video(self):
        # Create a steadily increasing signal.
        x = temporal([np.array([i]) for i in range(5)])
        # Check mean and absolute change.
        np.testing.assert_allclose(x, [2, 1])
        # Verify a zero logit yields even odds.
        self.assertAlmostEqual(score(dict(weights=np.array([1, -2]), bias=0), x), .5)


# Allow running this file directly.
if __name__ == "__main__":
    # Start the unit test runner.
    unittest.main()
