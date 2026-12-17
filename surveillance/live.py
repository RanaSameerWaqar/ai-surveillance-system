"""Share the latest analyzed camera image across all local viewers."""
from datetime import datetime
from threading import Condition, Thread
from time import monotonic

import cv2

from . import camera
from .monitor import Monitor, draw_marks
from .snapshots import SnapshotWriter


class LiveView:
    def __init__(self):
        self.changed = Condition()
        self.pending = None
        self.generation = 0
        self.closed = False
        self.process = None
        self.name = "Camera"
        self.state = ("Starting", [], None)
        self.threads = []

    def start(self):
        try:
            config = camera.load_camera()
        except ValueError:
            self.state = (camera.STATUS[camera.INVALID], [], None)
            return True
        if config is None:
            return False
        self.name = config.name
        self.threads = [Thread(target=task, daemon=True) for task in (self.analyze, self.receive)]
        for thread in self.threads:
            thread.start()
        return True

    def disconnect(self, message):
        with self.changed:
            self.generation += 1
            self.pending = None
            self.state = (message, [], None)

    def receive(self):
        retry = False
        try:
            with self.changed:
                if self.closed:
                    return
                self.process = camera.start_capture()
            for code, frame in camera.packets(self.process):
                if code:
                    message = camera.STATUS[code]
                    if code in (camera.BUSY, camera.INVALID):
                        self.disconnect(message)
                        return
                    if code != camera.CONNECTING:
                        retry = True
                        message += ". Waiting to reconnect"
                    elif retry:
                        message = "Reconnecting"
                    self.disconnect(message)
                else:
                    with self.changed:
                        if self.closed:
                            return
                        self.pending = (self.generation, frame, monotonic(), datetime.now().astimezone())
                        self.changed.notify()
        except Exception:
            pass
        if not self.closed:
            self.disconnect("Capture stopped. Restart the dashboard")
            if self.process:
                self.process.stdin.close()

    def analyze(self):
        session = None
        try:
            while True:
                with self.changed:
                    self.changed.wait_for(lambda: self.closed or self.pending is not None)
                    if self.closed:
                        return
                    generation, frame, now, stamp = self.pending
                    self.pending = None
                if session != generation:
                    monitor = Monitor(track_max_age=1.2)
                    writer = SnapshotWriter()
                    session = generation
                marks, fight = monitor.analyze(frame, now)
                labels = sorted({label for _, label in marks if label not in ("person", "phone")})
                if fight:
                    labels.append("Possible fight")
                if generation != self.generation:
                    continue
                writer.save(frame, monitor.events, now, stamp, "Live")
                draw_marks(frame, marks, writer, monitor.events, now)
                if fight:
                    cv2.putText(frame, "Possible fight", (12, 32), 0, .8, (0,0,255), 2)
                if frame.shape[1] > 1280:
                    scale = 1280 / frame.shape[1]
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    with self.changed:
                        if generation == self.generation:
                            self.state = ("Connected", labels, jpeg.tobytes())
        except Exception:
            with self.changed:
                self.closed = True
                self.disconnect("AI processing failed. Check models and restart")
                if self.process:
                    self.process.stdin.close()

    def close(self):
        with self.changed:
            self.closed = True
            self.changed.notify_all()
        if self.process:
            camera.shutdown(self.process)
        for thread in self.threads:
            thread.join(timeout=3)
