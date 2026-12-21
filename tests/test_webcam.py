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
from surveillance.live import LiveView
from surveillance.snapshots import Event as Snapshot, SnapshotWriter


class WebcamTests(unittest.TestCase):
    @patch("surveillance.camera.cv2.VideoCapture")
    def test_webcam_capture(self, factory):
        device = factory.return_value
        device.read.return_value = True, np.zeros((720,1280,3), np.uint8)
        send = Mock()
        camera.capture_webcam(0, Event(), send, once=True)
        factory.assert_called_once_with(0)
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
        with patch("surveillance.live.camera.load_camera") as load, patch("surveillance.live.Thread"):
            self.assertTrue(view.start())
            load.assert_not_called()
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
