# Handle calendar dates and precise time offsets.
from datetime import datetime, timedelta
# Build portable filesystem paths.
from pathlib import Path
# Isolate temporary files and handle cleanup.
from tempfile import TemporaryDirectory
# Define repeatable regression checks.
import unittest
# Replace external dependencies during controlled tests.
from unittest.mock import patch

# Use OpenCV image and video operations.
import cv2
# Use vectorized image and model calculations.
import numpy as np

# Use the deployed monitor interface.
from surveillance.monitor import Monitor
# Check time handling and image storage.
from surveillance.snapshots import CATEGORIES, Event, SnapshotWriter, event_time


# Exercise persistence without storing personal footage.
class SnapshotTests(unittest.TestCase):
    # Verify that the preview counts down using the same clock as the writer.
    def test_countdown(self):
        # Start the default timer.
        self.save(0, self.phone)
        # Observe the caption without opening a window.
        with patch("surveillance.snapshots.cv2.putText") as draw:
            # Just under a second remains.
            self.writer.draw_timers(self.frame.copy(), [self.phone], 59.1)
            # The timer must not round down to zero prematurely.
            self.assertIn("next photo 1s", draw.call_args.args[1])
            # An expired timer should not create another caption.
            self.writer.draw_timers(self.frame.copy(), [self.phone], 60)
            # Only the unexpired timer was visible.
            draw.assert_called_once()

    # Build an isolated fixture for each test.
    def setUp(self):
        # Allocate a temporary capture directory.
        self.temp = TemporaryDirectory()
        # Clean up even after a failed assertion.
        self.addCleanup(self.temp.cleanup)
        # Resolve the temporary output root.
        self.root = Path(self.temp.name)
        # Use the default one-minute cooldown.
        self.writer = SnapshotWriter(self.root)
        # Use black pixels to expose any drawing.
        self.frame = np.zeros((120,200,3),np.uint8)
        # Choose a local time near midnight.
        self.date = datetime.fromisoformat("2026-12-16T23:59:50+05:00")
        # Associate a device and body with track seven.
        self.phone = Event("phone_use", "possible phone use", 7, (10,10,70,90), ((20,20,10,20),))

    # Simulate recording time without sleeping.
    def save(self, seconds, *events):
        # Advance the wall clock and elapsed seconds together.
        return self.writer.save(self.frame, events, seconds,
                                self.date + timedelta(seconds=seconds), "Live")

    # Verify the exact cooldown boundary across dates.
    def test_repeat_across_midnight(self):
        # Check all event folders are created.
        self.assertEqual(set(p.name for p in self.root.iterdir()),set(CATEGORIES))
        # Capture the initial event immediately.
        first, = self.save(0,self.phone)
        # Verify the starting calendar date.
        self.assertIn("2026-12-16_23-59-50", first.name)
        # Block captures even just before expiry.
        self.assertFalse(self.save(59.999,self.phone))
        # Allow the same track exactly one minute later.
        second, = self.save(60,self.phone)
        # Check the updated calendar date.
        self.assertIn("2026-12-17_00-00-50", second.name)
        # Ensure the earlier JPEG survived.
        self.assertEqual(len(list(first.parent.glob("*.jpg"))),2)
        # Decode the actual output.
        image = cv2.imread(str(first))
        # Verify room for a timestamp.
        self.assertGreater(image.shape[0],120)
        # Check for visible caption pixels.
        self.assertGreater(image[:-120].max(),200)
        # Check the highlighted region.
        self.assertGreater(image[-120:].max(),200)
        # Keep inference pixels unchanged.
        self.assertFalse(self.frame.any())

    # Isolate timers by event and person.
    def test_independent_tracks_and_scene(self):
        # Simulate a second person using a phone.
        other = Event("phone_use","possible phone use",8)
        # Add another event for the first person.
        smoke = Event("smoking","possible smoking",7)
        # Treat a fight as a scene event.
        fight = Event("fighting","possible fight")
        # Suppress repeated scene alerts in the same frame.
        self.assertEqual(len(self.save(1,self.phone,other,smoke,fight,fight)),4)
        # Keep all active timers in effect.
        self.assertFalse(self.save(5,other,smoke,fight))
        # Allow independent timers to expire together.
        self.assertEqual(len(self.save(61,other,smoke,fight)),3)

    # Test known and unknown recording dates.
    def test_recording_time(self):
        # Add playback time to an explicit start date.
        stamp, label = event_time(self.date, 15, self.date)
        # Cross midnight during playback.
        self.assertEqual(stamp.day,17)
        # Identify the original recording clock.
        self.assertIn("Recorded",label)
        # Omit start metadata.
        stamp, label = event_time(self.date, 15)
        # Keep the actual review date.
        self.assertEqual(stamp,self.date)
        # Label the fallback clock honestly.
        self.assertIn("Reviewed",label)
        # Retain the exact video offset.
        self.assertIn("0:00:15",label)

    # Ensure failed writes do not consume cooldown.
    def test_failed_write_can_retry(self):
        # Simulate a JPEG encoder failure.
        with patch("cv2.imencode", return_value=(False,None)), patch("sys.stderr"):
            # Return no successful filenames.
            self.assertFalse(self.save(0,self.phone))
        # Allow the following frame to retry.
        self.assertTrue(self.save(.01,self.phone))
        # Include nonfinite and nonpositive durations.
        for bad in [0,-1,float("nan"),float("inf")]:
            # Require a configuration error.
            with self.assertRaises(ValueError):
                # Exercise the writer directly.
                SnapshotWriter(self.root,bad)

    @staticmethod
    def held_phone(app, device):
        x,y,w,h = device
        k = np.zeros((17,3),np.float32)
        k[5:7] = [(20,40,1),(60,40,1)]
        k[7] = [30,95,1]
        k[9] = [x+w/2,y+h,1]
        app.poses = {(0,0,80,100):k}

    # Test the interface between monitor and writer.
    @patch("surveillance.monitor.cv2.dnn.readNet")
    def test_only_sustained_alerts_create_stills(self, _):
        # Use a mocked detector.
        app = Monitor()
        # Disable unrelated classifiers.
        app.models.clear()
        self.held_phone(app,[20,20,10,20])
        # Feed the same body and phone three times.
        with patch.object(app, "detect", return_value=([[0,0,80,100]],[[20,20,10,20]])):
            # Span the confirmation interval.
            for t in (0,.2,.45):
                # Update the real alert state.
                app.analyze(self.frame,t)
                # Save only the events emitted for that frame.
                paths = self.save(t,*app.events)
                # Expect a single capture after confirmation.
                self.assertEqual(len(paths),int(t==.45))
            # Preserve the temporary track ID.
            self.assertEqual(app.events[0].track,1)
            # Preserve the matching device coordinates.
            self.assertEqual(app.events[0].phones,((20,20,10,20),))
            # Route to the phone use folder.
            self.assertEqual(paths[0].parent.name,"phone_use")

    @patch("surveillance.monitor.cv2.dnn.readNet")
    def test_phone_positions_share_one_timer(self, _):
        app = Monitor()
        app.models.clear()
        person = [0,0,80,100]
        for i, device in enumerate(([20,55,10,20], [65,5,10,20])):
            self.held_phone(app, device)
            with patch.object(app, "detect", return_value=([person],[device])):
                for t in (0,.2,.45):
                    app.analyze(self.frame, i*.6+t)
                self.assertEqual([e.category for e in app.events], ["phone_use"])
                self.assertEqual(len(self.save(i*.6+t, *app.events)), 1-i)
        self.assertEqual(CATEGORIES, ("phone_use", "smoking", "fighting", "harassment"))

    @patch("surveillance.monitor.cv2.dnn.readNet")
    def test_slow_recorder_confirmation_and_gap_reset(self, _):
        app = Monitor(track_max_age=1.2, confirmation_gap=1.2)
        app.models.clear()
        self.held_phone(app,[20,20,10,20])
        with patch.object(app, "detect", return_value=([[0,0,80,100]], [[20,20,10,20]])):
            for t in (0, .79, 2.1, 2.89, 3.68):
                app.analyze(self.frame, t)
                paths = self.save(t, *app.events)
                self.assertEqual(len(paths), int(t == 3.68))
            self.assertEqual(paths[0].parent.name, "phone_use")
