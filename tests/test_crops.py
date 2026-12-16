# Exchange structured records as JSON.
import json
# Build portable filesystem paths.
from pathlib import Path
# Isolate temporary files and handle cleanup.
import tempfile
# Define repeatable regression checks.
import unittest
# Replace external dependencies during controlled tests.
from unittest.mock import patch

# Use OpenCV image and video operations.
import cv2
# Use vectorized image and model calculations.
import numpy as np

# Exercise the annotation crop workflow.
from surveillance.crops import extract_video, proposed_head_crop
# Use the deployed monitor interface.
from surveillance.monitor import PersonTracker


# Simulate a finite OpenCV camera.
class FakeCapture:
    # Configure an in-memory clip.
    def __init__(self, frames, fps=2):
        # Copy frames before consuming them.
        self.frames = list(frames)
        # Expose a known sampling rate.
        self.fps = fps
        # Track cleanup explicitly.
        self.released = False

    # Simulate the open-state query.
    def isOpened(self):
        # Treat the fixture as readable.
        return True

    # Emulate OpenCV metadata access.
    def get(self, prop):
        # Recognize rate requests.
        if prop == cv2.CAP_PROP_FPS:
            # Return the configured rate.
            return self.fps
        # Supply a neutral value for other fields.
        return 0

    # Simulate sequential frame reads.
    def read(self):
        # Check whether playback has ended.
        if not self.frames:
            # Mirror the OpenCV end-of-file result.
            return False, None
        # Consume the next frame.
        return True, self.frames.pop(0)

    # Expose cleanup to assertions.
    def release(self):
        # Record that the handle was released.
        self.released = True


# Replace inference with predetermined boxes.
class FakeMonitor:
    # Configure deterministic detections.
    def __init__(self, detections):
        # Consume one box list per frame.
        self.detections = iter(detections)
        # Retain real track assignment logic.
        self.person_tracker = PersonTracker()

    # Match the monitor detection interface.
    def detect(self, frame):
        # Return people without devices.
        return next(self.detections), []


# Validate crop geometry and metadata.
class CropTests(unittest.TestCase):
    # Check padding at the top-left corner.
    def test_crop_coordinates_are_padded_and_clamped_to_frame(self):
        # Use known frame boundaries.
        frame = np.zeros((60, 80, 3), dtype=np.uint8)

        # Start partially outside the frame.
        crop, crop_box = proposed_head_crop(frame, [-10, -5, 40, 100])

        # Verify the clipped source rectangle.
        self.assertEqual(crop_box, [0, 0, 34, 35])
        # Match pixel dimensions to the box.
        self.assertEqual(crop.shape, (35, 34, 3))

    # Exercise malformed detection inputs.
    def test_invalid_or_empty_crop_returns_none(self):
        # Provide a valid reference image.
        frame = np.zeros((60, 80, 3), dtype=np.uint8)

        # Try missing, incomplete, empty and nonfinite boxes.
        for box in (None, [1, 2, 3], [1, 2, 0, 10], [float("nan"), 2, 3, 4]):
            # Identify each failing case independently.
            with self.subTest(box=box):
                # Reject unusable proposals.
                self.assertIsNone(proposed_head_crop(frame, box))
        # Reject an empty source.
        self.assertIsNone(proposed_head_crop(np.empty((0, 0, 3)), [1, 2, 3, 4]))
        # Reject boxes beyond the image.
        self.assertIsNone(proposed_head_crop(frame, [100, 100, 10, 10]))

    # Verify saved files and manifest fields together.
    def test_manifest_contains_source_frame_track_and_crop_metadata(self):
        # Prepare a uniform input.
        frame = np.full((100, 120, 3), 127, dtype=np.uint8)
        # Simulate a single decoded frame.
        capture = FakeCapture([frame])
        # Inject one visible body.
        monitor = FakeMonitor([[[20, 10, 40, 80]]])

        # Isolate generated files.
        with tempfile.TemporaryDirectory() as directory:
            # Replace the physical source.
            with patch("surveillance.crops.cv2.VideoCapture", return_value=capture):
                # Inject the deterministic monitor.
                with patch("surveillance.crops.Monitor", return_value=monitor):
                    # Export using a known session name.
                    result = extract_video(
                        "office.mp4", directory, session_id="office-session"
                    )

            # Locate the returned manifest.
            manifest_path = Path(result["manifest_path"])
            # Read individual JSON entries.
            records = [
                json.loads(line)
                for line in manifest_path.read_text(encoding="utf-8").splitlines()
            ]
            # Count the completed export.
            self.assertEqual(result["saved_crops"], 1)
            # Confirm cleanup after extraction.
            self.assertTrue(capture.released)
            # Expect one record per written image.
            self.assertEqual(len(records), 1)
            # Inspect the sole entry.
            record = records[0]
            # Verify session grouping.
            self.assertEqual(record["source_session_id"], "office-session")
            # Check the source basename.
            self.assertEqual(record["source_filename"], "office.mp4")
            # Check zero-based frame numbering.
            self.assertEqual(record["frame_index"], 0)
            # Verify the initial playback offset.
            self.assertEqual(record["timestamp"], 0)
            # Check the first temporary ID.
            self.assertEqual(record["temporary_track_id"], 1)
            # Retain the original pixel dimensions.
            self.assertEqual(
                record["original_frame_dimensions"], {"width": 120, "height": 100}
            )
            # Preserve the detector box.
            self.assertEqual(record["person_bbox"], [20, 10, 40, 80])
            # Record the padded rectangle.
            self.assertEqual(record["crop_bbox"], [16, 6, 48, 36])
            # Verify the referenced file exists.
            self.assertTrue((Path(directory) / record["crop_filename"]).is_file())

    # Check independent sampling clocks.
    def test_sampling_interval_is_enforced_independently_per_track(self):
        # Generate five equally spaced frames.
        frames = [np.zeros((100, 160, 3), dtype=np.uint8) for _ in range(5)]
        # Repeat two distinct body locations.
        detections = [
            [[10, 10, 40, 80], [100, 10, 40, 80]] for _ in frames
        ]
        # Simulate half-second increments.
        capture = FakeCapture(frames, fps=2)
        # Keep tracking active across observations.
        monitor = FakeMonitor(detections)

        # Use a temporary export location.
        with tempfile.TemporaryDirectory() as directory:
            # Replace disk video decoding.
            with patch("surveillance.crops.cv2.VideoCapture", return_value=capture):
                # Supply both people each time.
                with patch("surveillance.crops.Monitor", return_value=monitor):
                    # Sample at one-second intervals.
                    result = extract_video(
                        "office.mp4", directory, "office-session", sample_interval=1
                    )

            # Read the resulting export log.
            records = [
                json.loads(line)
                for line in Path(result["manifest_path"])
                .read_text(encoding="utf-8")
                .splitlines()
            ]

        # Expect three samples per person.
        self.assertEqual(result["saved_crops"], 6)
        # Compare timestamps independently by ID.
        self.assertEqual(
            {
                track_id: [row["timestamp"] for row in records
                           if row["temporary_track_id"] == track_id]
                for track_id in (1, 2)
            },
            {1: [0, 1, 2], 2: [0, 1, 2]},
        )


# Support direct test execution.
if __name__ == "__main__":
    # Run the test module.
    unittest.main()
