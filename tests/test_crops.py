import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from surveillance.crops import extract_video, proposed_head_crop
from surveillance.monitor import PersonTracker


class FakeCapture:
    def __init__(self, frames, fps=2):
        self.frames = list(frames)
        self.fps = fps
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        return 0

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


class FakeMonitor:
    def __init__(self, detections):
        self.detections = iter(detections)
        self.person_tracker = PersonTracker()

    def detect(self, frame):
        return next(self.detections), []


class CropTests(unittest.TestCase):
    def test_crop_coordinates_are_padded_and_clamped_to_frame(self):
        frame = np.zeros((60, 80, 3), dtype=np.uint8)

        crop, crop_box = proposed_head_crop(frame, [-10, -5, 40, 100])

        self.assertEqual(crop_box, [0, 0, 34, 35])
        self.assertEqual(crop.shape, (35, 34, 3))

    def test_invalid_or_empty_crop_returns_none(self):
        frame = np.zeros((60, 80, 3), dtype=np.uint8)

        for box in (None, [1, 2, 3], [1, 2, 0, 10], [float("nan"), 2, 3, 4]):
            with self.subTest(box=box):
                self.assertIsNone(proposed_head_crop(frame, box))
        self.assertIsNone(proposed_head_crop(np.empty((0, 0, 3)), [1, 2, 3, 4]))
        self.assertIsNone(proposed_head_crop(frame, [100, 100, 10, 10]))

    def test_manifest_contains_source_frame_track_and_crop_metadata(self):
        frame = np.full((100, 120, 3), 127, dtype=np.uint8)
        capture = FakeCapture([frame])
        monitor = FakeMonitor([[[20, 10, 40, 80]]])

        with tempfile.TemporaryDirectory() as directory:
            with patch("surveillance.crops.cv2.VideoCapture", return_value=capture):
                with patch("surveillance.crops.Monitor", return_value=monitor):
                    result = extract_video(
                        "office.mp4", directory, session_id="office-session"
                    )

            manifest_path = Path(result["manifest_path"])
            records = [
                json.loads(line)
                for line in manifest_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(result["saved_crops"], 1)
            self.assertTrue(capture.released)
            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(record["source_session_id"], "office-session")
            self.assertEqual(record["source_filename"], "office.mp4")
            self.assertEqual(record["frame_index"], 0)
            self.assertEqual(record["timestamp"], 0)
            self.assertEqual(record["temporary_track_id"], 1)
            self.assertEqual(
                record["original_frame_dimensions"], {"width": 120, "height": 100}
            )
            self.assertEqual(record["person_bbox"], [20, 10, 40, 80])
            self.assertEqual(record["crop_bbox"], [16, 6, 48, 36])
            self.assertTrue((Path(directory) / record["crop_filename"]).is_file())

    def test_sampling_interval_is_enforced_independently_per_track(self):
        frames = [np.zeros((100, 160, 3), dtype=np.uint8) for _ in range(5)]
        detections = [
            [[10, 10, 40, 80], [100, 10, 40, 80]] for _ in frames
        ]
        capture = FakeCapture(frames, fps=2)
        monitor = FakeMonitor(detections)

        with tempfile.TemporaryDirectory() as directory:
            with patch("surveillance.crops.cv2.VideoCapture", return_value=capture):
                with patch("surveillance.crops.Monitor", return_value=monitor):
                    result = extract_video(
                        "office.mp4", directory, "office-session", sample_interval=1
                    )

            records = [
                json.loads(line)
                for line in Path(result["manifest_path"])
                .read_text(encoding="utf-8")
                .splitlines()
            ]

        self.assertEqual(result["saved_crops"], 6)
        self.assertEqual(
            {
                track_id: [row["timestamp"] for row in records
                           if row["temporary_track_id"] == track_id]
                for track_id in (1, 2)
            },
            {1: [0, 1, 2], 2: [0, 1, 2]},
        )


if __name__ == "__main__":
    unittest.main()
