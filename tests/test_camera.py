"""Offline CCTV checks. No real recorder or private configuration required."""
from datetime import datetime
import json
from pathlib import Path
import tempfile
from threading import Event, Thread
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from surveillance import camera
from surveillance.dashboard import serve
from surveillance.live import LiveView


class CameraTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / ".env.camera"
        self.template = (camera.ROOT / ".env.camera.example").read_text()
        self.settings = (self.template.replace("=false", "=true")
                         .replace("CAMERA_IP=", "CAMERA_IP=192.0.2.1")
                         .replace("CAMERA_USERNAME=", "CAMERA_USERNAME=a@b")
                         .replace("CAMERA_PASSWORD=", "CAMERA_PASSWORD=p#:/% =?"))
        self.path.write_text(self.settings)
        self.config = camera.load_camera(self.path)

    def test_configuration(self):
        self.assertIn("a%40b:p%23%3A%2F%25%20%3D%3F@", self.config.url)
        self.assertTrue(self.config.url.endswith("/Streaming/Channels/102"))
        self.assertNotIn(self.config.host, repr(self.config))
        self.path.write_text(self.settings.replace("=102", "=201"))
        self.assertTrue(camera.load_camera(self.path).url.endswith("/201"))
        self.path.write_text(self.template)
        self.assertIsNone(camera.load_camera(self.path))
        self.path.unlink()
        self.assertIsNone(camera.load_camera(self.path))

    def test_invalid_settings_are_private(self):
        for value in ("CAMERA_PORT", "CAMERA_CHANNEL", "CAMERA_IP", "CAMERA_NAME"):
            self.path.write_text(self.settings.replace(value+"=", value+"=private!"))
            with self.assertRaisesRegex(ValueError, "^Check private camera settings$"):
                camera.load_camera(self.path)

    def test_single_owner(self):
        with self.path.open("rb+") as first, self.path.open("rb+") as second:
            camera.acquire(first)
            with self.assertRaises(OSError):
                camera.acquire(second)

    @patch.dict("os.environ")
    @patch("cv2.VideoCapture")
    def test_reconnect_and_release(self, factory):
        first, second = Mock(), Mock()
        frame = np.zeros((20,20,3), np.uint8)
        first.read.side_effect = [(True, frame),(False,None)]
        second.read.return_value = (True, frame)
        factory.side_effect = [first,second]
        stop = Event()
        codes = []
        def send(code, image=None):
            codes.append(code)
            if codes.count(0) == 2:
                stop.set()
        with patch.object(stop, "wait") as wait:
            camera.capture(self.config, stop, send)
            wait.assert_called_once_with(self.config.delay)
        self.assertEqual(codes,[camera.CONNECTING,0,camera.LOST,camera.CONNECTING,0])
        first.release.assert_called_once()
        second.release.assert_called_once()

    @patch.dict("os.environ")
    @patch("socket.create_connection")
    @patch("cv2.VideoCapture")
    def test_network_and_access_failure(self, factory, connect):
        send = Mock()
        connect.side_effect = OSError(self.config.url)
        camera.capture(self.config, Event(), send, once=True)
        send.assert_called_with(camera.NETWORK)
        connect.side_effect = None
        factory.return_value.isOpened.return_value = False
        camera.capture(self.config, Event(), send, once=True)
        send.assert_called_with(camera.OPEN_FAILED)
        factory.return_value.release.assert_called_once()

    def test_local_view_and_real_pipeline(self):
        view = LiveView()
        view.name = self.config.name
        frame = np.zeros((360,640,3), np.uint8)
        view.pending = (0,frame,monotonic(),datetime.now().astimezone())
        with patch("surveillance.live.SnapshotWriter") as writer, serve(self.root) as server:
            self.addCleanup(view.close)
            thread = Thread(target=view.analyze, daemon=True)
            view.threads.append(thread)
            thread.start()
            deadline = monotonic()+40
            while view.state[0] == "Starting" and monotonic()<deadline:
                sleep(.05)
            self.assertEqual(view.state[0],"Connected")
            writer.return_value.save.assert_called_once()
            server.live = view
            Thread(target=server.serve_forever,daemon=True).start()
            url = f"http://127.0.0.1:{server.server_port}/live"
            try:
                with self.assertRaises(HTTPError) as error:
                    urlopen(url)
                self.assertEqual(error.exception.code,403)
                error.exception.close()
                with urlopen(Request(url,headers={"X-Local-Viewer":"1"})) as response:
                    info = json.loads(response.headers["X-Camera"])
                    self.assertEqual(set(info),{"name","status","alerts"})
                    self.assertNotIn(self.config.host,str(response.headers))
                    self.assertEqual(response.headers["Cache-Control"],"no-store")
                    pixels = cv2.imdecode(np.frombuffer(response.read(),np.uint8),1)
                    self.assertEqual(pixels.shape,frame.shape)
            finally:
                server.shutdown()

    def test_worker_handles_local_recorder_denial(self):
        # Run the actual Windows child against a disposable loopback recorder.
        import shutil
        import socket
        from threading import Timer

        package = self.root / "surveillance"
        package.mkdir()
        for name in ("__init__.py", "camera.py", "paths.py"):
            shutil.copy(camera.ROOT / "surveillance" / name, package)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(10)
            settings = self.settings.replace("192.0.2.1", "127.0.0.1")
            self.path.write_text(settings.replace("=554", "=" + str(listener.getsockname()[1])))
            received = Event()

            def deny():
                try:
                    with listener.accept()[0]:
                        pass
                    with listener.accept()[0] as client:
                        client.settimeout(5)
                        if client.recv(4096):
                            received.set()
                        client.sendall(b"RTSP/1.0 401 Unauthorized\r\nCSeq: 1\r\n\r\n")
                except OSError:
                    return

            Thread(target=deny, daemon=True).start()
            with patch.object(camera, "ROOT", self.root):
                process = camera.start_capture(once=True)
            timeout = Timer(15, process.kill)
            timeout.start()
            try:
                messages = camera.packets(process)
                self.assertEqual(next(messages), (camera.CONNECTING, None))
                self.assertEqual(next(messages), (camera.OPEN_FAILED, None))
                self.assertTrue(received.is_set())
            finally:
                timeout.cancel()
                camera.shutdown(process)
