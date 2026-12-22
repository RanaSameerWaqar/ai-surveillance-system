"""Exercise webcam capture and isolated dashboard storage without filming anyone."""
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request, urlopen

import numpy as np
from surveillance import camera
from surveillance.dashboard import serve, inventory
from surveillance.live import LiveView, analysis_view, restore_box
from surveillance.snapshots import Event as Snapshot, SnapshotWriter


class WebcamTests(unittest.TestCase):
    def test_low_res_analysis_upscales_and_restores_boxes(self):
        frame = np.zeros((360, 640, 3), np.uint8)
        view, scale = analysis_view(frame)
        self.assertEqual(view.shape[1], 1280)
        self.assertEqual(view.shape[0], 720)
        self.assertEqual(restore_box((100, 50, 40, 80), scale), (50, 25, 20, 40))
        same, identity = analysis_view(np.zeros((720, 1280, 3), np.uint8))
        self.assertEqual(identity, 1.0)
        self.assertEqual(same.shape[1], 1280)

    def test_cropped_pose_requires_face_shoulders_and_wrist(self):
        from surveillance.monitor import webcam_upper_body
        points = np.zeros((17, 3))
        points[[0, 1, 5, 6, 9]] = [
            (310, 160, .9), (330, 145, .9), (180, 280, .9),
            (450, 280, .9), (395, 245, .9)]
        box = (90, 40, 460, 440)
        self.assertTrue(webcam_upper_body(box, points, 640, 480))
        cropped_hands = points.copy()
        cropped_hands[9, 2] = 0
        self.assertTrue(webcam_upper_body(box, cropped_hands, 640, 480))
        for missing in (0, 5):
            partial = points.copy()
            partial[missing, 2] = 0
            self.assertFalse(webcam_upper_body(box, partial, 640, 480))

    @patch("surveillance.camera.cv2.VideoCapture")
    def test_webcam_capture(self, factory):
        device = factory.return_value
        device.read.return_value = True, np.zeros((720,1280,3), np.uint8)
        send = Mock()
        camera.capture_webcam(0, Event(), send, once=True)
        factory.assert_called_once_with(0, camera.cv2.CAP_DSHOW if camera.os.name == "nt" else camera.cv2.CAP_ANY)
        self.assertEqual(send.call_args.args[0],0)
        self.assertEqual(send.call_args.args[1].shape,(360,640,3))
        device.release.assert_called_once()

    @patch("surveillance.camera.cv2.VideoCapture")
    def test_device_unavailable(self, factory):
        factory.return_value.isOpened.return_value = False
        send = Mock()
        camera.capture_webcam(1, Event(), send, once=True)
        send.assert_called_with(camera.OPEN_FAILED)
        factory.return_value.release.assert_called_once()

    def test_no_recorder_config_or_shared_lock(self):
        view = LiveView(webcam=0)
        self.assertEqual(view.root,LiveView().root/"webcam")
        with patch("surveillance.live.camera.load_camera") as load, patch("surveillance.live.Thread") as thread:
            self.assertTrue(view.start())
            load.assert_not_called()
            self.assertEqual(thread.call_count, 3)
        with patch("surveillance.camera.subprocess.Popen") as popen:
            camera.start_capture(webcam=0)
            self.assertEqual(popen.call_args.args[0][-2:],["--webcam","0"])
            camera.start_capture()
            self.assertNotIn("--webcam",popen.call_args.args[0])

    def test_isolated_webcam_library(self):
        frame = np.zeros((360,640,3),np.uint8)
        with TemporaryDirectory() as tmp:
            room = Path(tmp).resolve()
            webcam = room/"webcam"
            SnapshotWriter(room).save(frame,[Snapshot("fighting","possible fight")],1,datetime.now(),"Live")
            view = LiveView(webcam=0)
            view.root = webcam
            with patch("surveillance.camera.start_capture") as start, patch(
                    "surveillance.camera.packets",return_value=[(0,frame)]):
                view.receive()
                start.assert_called_once_with(webcam=0)
            self.assertEqual([r["category"] for r in inventory(webcam)],["startup"])
            with serve(webcam, webcam=True) as server:
                Thread(target=server.serve_forever, daemon=True).start()
                url = f"http://127.0.0.1:{server.server_port}"
                try:
                    with urlopen(url) as response:
                        self.assertIn(b"Laptop webcam dashboard", response.read())
                    with urlopen(url+"/inventory") as response:
                        library = json.load(response)
                    self.assertEqual(len(library["rows"]),1)
                    headers={"X-Local-Viewer":"1","X-Revision":library["revision"],"Origin":url}
                    with urlopen(Request(url+"/delete-all",data=b"",headers=headers)) as response:
                        self.assertEqual(json.load(response)["deleted"],1)
                finally:
                    server.shutdown()
            self.assertFalse(inventory(webcam))
            self.assertEqual(len(inventory(room)),1)
