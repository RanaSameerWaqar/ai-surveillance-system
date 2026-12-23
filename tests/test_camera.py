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
    def test_desk_packet_does_not_replace_preview_or_survive_disconnect(self):
        from io import BytesIO
        child = Mock()
        child.stdout = BytesIO(camera.HEADER.pack(camera.DESK|3,2)+bytes(range(18))+
                               camera.HEADER.pack(0,camera.LOST)+
                               camera.HEADER.pack(4,2)+bytes(range(24)))
        frames = list(camera.packets(child))
        self.assertEqual([code for code,_ in frames],[camera.DESK,camera.LOST,0])
        view = LiveView()
        with patch("surveillance.camera.start_capture"), patch(
                "surveillance.camera.packets",return_value=frames), patch.object(view,"disconnect") as reset:
            view.receive()
        self.assertIsNone(view.desk)
        self.assertIs(view.pending[1],frames[-1][1])

    def test_room_frame_sizes(self):
        main = np.zeros((1296, 2304, 3), np.uint8)
        analysis = camera.limit_width(main, camera.ROOM_WIDTH)
        preview = camera.limit_width(main, camera.PREVIEW_WIDTH)
        self.assertEqual(analysis.shape, (720, 1280, 3))
        self.assertEqual(preview.shape, (288, 512, 3))
        self.assertIs(camera.limit_width(preview, camera.ROOM_WIDTH), preview)

    @patch.dict("os.environ")
    @patch("surveillance.camera.monotonic", side_effect=[1., 1.02, 1.20])
    @patch("cv2.VideoCapture")
    def test_sample_drains_without_converting_every_frame(self, factory, clock):
        stream = factory.return_value
        stream.retrieve.return_value = True, np.zeros((20,20,3), np.uint8)
        stop = Event()
        frames = []
        def send(code, frame=None):
            if frame is not None:
                frames.append(frame)
                if len(frames) == 2:
                    stop.set()
        camera.capture(self.config, stop, send, sample=True)
        self.assertEqual(stream.grab.call_count, 3)
        self.assertEqual(stream.retrieve.call_count, 2)
        stream.release.assert_called_once()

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
            while view.overlay is None and not view.closed and monotonic()<deadline:
                sleep(.05)
            self.assertIsNotNone(view.overlay)
            # Simulate a finished inference on a fresh frame after loading models.
            with view.changed:
                view.overlay = (monotonic(), *view.overlay[1:])
                view.display = (0,frame,monotonic(),frame.shape)
            preview = Thread(target=view.preview, daemon=True)
            view.threads.append(preview)
            preview.start()
            with view.changed:
                view.changed.wait_for(lambda: view.serial > 0, timeout=3)
            self.assertEqual(view.state[0],"Connected")
            self.assertTrue(writer.return_value.save.called)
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
                    self.assertEqual(pixels.shape,(288,512,3))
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

    def test_video_moves_while_ai_is_busy(self):
        view = LiveView()
        self.addCleanup(view.close)
        preview = Thread(target=view.preview, daemon=True)
        view.threads.append(preview)
        preview.start()
        now = monotonic()
        view.overlay = (now, (360,640,3), [([20,20,40,80], "person")], False,
                        ["test alert"], [], None)
        for serial in (1,2):
            frame = np.full((360,640,3),serial*50,np.uint8)
            with view.changed:
                view.display = (0,frame,monotonic(),frame.shape)
                view.changed.notify_all()
                self.assertTrue(view.changed.wait_for(lambda:view.serial>=serial, timeout=3))
            pixels = cv2.imdecode(np.frombuffer(view.state[2],np.uint8),1)
            self.assertEqual(int(pixels[-1,-1,0]),serial*50)
            self.assertTrue((frame==serial*50).all())
        # AI can fall behind without losing the stream. Suppress stale
        # alerts but keep the connection status stable.
        for serial,overlay in enumerate(((now-10,*view.overlay[1:]),None),3):
            with view.changed:
                view.overlay = overlay
                view.display = (0,frame,monotonic(),frame.shape)
                view.changed.notify_all()
                self.assertTrue(view.changed.wait_for(lambda:view.serial>=serial, timeout=3))
                self.assertEqual(view.state[:2],("Connected",[]))
                self.assertTrue(view.state[2])
        view.disconnect("Reconnecting")
        self.assertEqual(view.state,("Reconnecting",[],None))
        self.assertIsNone(view.overlay)

    def test_stale_video_and_partial_capture_are_not_served(self):
        from io import BytesIO
        view = LiveView()
        view.preview_time = monotonic()-3
        view.state = ("Connected",["old"],b"old frame")
        self.assertIsNone(view.latest(None)[1][2])
        child = Mock()
        child.stdout = BytesIO(camera.HEADER.pack(2,2)+bytes(range(12))+
                               camera.HEADER.pack(camera.PREVIEW|2,2)+bytes(range(12))+
                               camera.HEADER.pack(2,2)+b"truncated")
        frames = list(camera.packets(child))
        self.assertEqual([code for code,frame in frames],[0,camera.PREVIEW])
        self.assertEqual(frames[0][1].shape,(2,2,3))

    def test_live_automatic_phone_snapshot(self):
        from surveillance.monitor import Monitor
        from surveillance.snapshots import SnapshotWriter
        from surveillance.dashboard import inventory

        with patch("surveillance.monitor.cv2.dnn.readNet"):
            monitor = Monitor(track_max_age=2.5, confirmation_gap=1.8, live=True)
        monitor.models.clear()
        person = [0, 0, 100, 200]
        points = np.zeros((17,3), np.float32)
        points[5:7] = [(30,40,1),(70,40,1)]
        points[7] = (40,100,1)
        points[9] = (45,62,1)
        monitor.poses = {tuple(person):points}
        writer = SnapshotWriter(self.root)
        (self.root / "phone_use").rmdir()
        view = LiveView()
        frame = np.zeros((360,640,3), np.uint8)
        with patch("surveillance.live.Monitor", return_value=monitor), patch(
                "surveillance.live.SnapshotWriter", return_value=writer), patch.object(
                monitor, "detect") as detect:
            worker = Thread(target=view.analyze, daemon=True)
            view.threads.append(worker)
            worker.start()
            try:
                for i in range(6):
                    detect.return_value = ([person], [] if i in (1,3) else [[40,50,10,10]])
                    with view.changed:
                        view.pending = (0,frame,i*.7,datetime.now().astimezone())
                        view.changed.notify_all()
                        self.assertTrue(view.changed.wait_for(
                            lambda: view.overlay is not None and view.overlay[0] == i*.7, 3))
                    self.assertEqual(len(inventory(self.root)), int(i>=4))
                row, = inventory(self.root)
                self.assertEqual(row["category"],"phone_use")
                self.assertIsNotNone(cv2.imread(str(self.root/"phone_use"/row["name"])))
            finally:
                view.close()

    def test_first_frame_saved_once_even_after_reconnect(self):
        from surveillance.snapshots import SnapshotWriter
        from surveillance.dashboard import inventory
        first = np.full((240,320,3), 80, np.uint8)
        later = np.zeros_like(first)
        stream = [(camera.CONNECTING,None),(0,first),(0,later),
                  (camera.LOST,None),(camera.CONNECTING,None),(0,later)]
        with patch("surveillance.live.SnapshotWriter", return_value=SnapshotWriter(self.root)), patch(
                "surveillance.camera.start_capture"), patch("surveillance.camera.packets",return_value=stream):
            LiveView().receive()
            self.assertFalse(inventory(self.root))
            LiveView(webcam=0).receive()
        row, = inventory(self.root)
        self.assertEqual(row["category"],"startup")
        image = cv2.imread(str(self.root/"startup"/row["name"]))
        self.assertAlmostEqual(float(image[-10:].mean()),80,delta=2)
