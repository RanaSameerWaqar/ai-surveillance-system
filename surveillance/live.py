"""Capture, preview and analyze independently, keeping only the newest frame."""
from dataclasses import replace
from datetime import datetime
from threading import Condition, Thread
from time import monotonic

import cv2

from . import camera, heads
from .monitor import Monitor, draw_marks
from .paths import ROOT
from .snapshots import Event, SnapshotWriter

ANALYSIS_WIDTH = camera.ROOM_WIDTH


def analysis_view(frame):
    """Upscale a low-res CCTV frame so tiled pose checks can see distant desks."""
    height, width = frame.shape[:2]
    if width >= ANALYSIS_WIDTH:
        return frame, 1.0
    scale = ANALYSIS_WIDTH / width
    resized = cv2.resize(frame, (ANALYSIS_WIDTH, max(1, round(height * scale))),
                         interpolation=cv2.INTER_LINEAR)
    return resized, scale


def restore_box(box, scale):
    if scale == 1:
        return tuple(box)
    return tuple(round(v / scale) for v in box)


class LiveView:
    def __init__(self, webcam=None):
        self.webcam = webcam
        self.root = ROOT / "avidence"
        if webcam is not None:
            self.root = self.root / "webcam"
        self.changed = Condition()
        self.pending = None
        self.desk = None
        self.display = None
        self.overlay = None
        self.heads = {}
        self.serial = 0
        self.preview_time = None
        self.generation = 0
        self.closed = False
        self.process = None
        self.name = "Camera" if webcam is None else f"Laptop Webcam {webcam}"
        self.state = ("Starting", [], None)
        self.threads = []
        self.metrics = {}

    def start(self):
        if self.webcam is None:
            try:
                config = camera.load_camera()
            except ValueError:
                self.state = (camera.STATUS[camera.INVALID], [], None)
                return True
            if config is None:
                return False
            self.name = config.name
        # Leave CPU time for the decoder and browser on dual core machines.
        cv2.setNumThreads(min(2, cv2.getNumThreads()))
        tasks = [self.preview, self.analyze, self.receive]
        # Close-up laptop frames already fill the pose model. The room head
        # scanner adds false person boxes on glass and background clutter.
        if self.webcam is None and heads.MODEL.is_file():
            tasks.append(self.scan_heads)
        self.threads = [Thread(target=task, daemon=True) for task in tasks]
        for thread in self.threads:
            thread.start()
        return True

    def disconnect(self, message):
        with self.changed:
            self.generation += 1
            self.pending = None
            self.desk = None
            self.display = None
            self.metrics = {}
            self.heads = {}
            self.overlay = None
            self.preview_time = None
            self.publish(message, [], None)

    def publish(self, status, alerts, image):
        # Called with the condition held.
        self.state = status, alerts, image
        self.serial += 1
        self.changed.notify_all()

    def latest(self, after):
        with self.changed:
            self.changed.wait_for(lambda: self.closed or str(self.serial) != after, timeout=1)
            if self.preview_time is not None and monotonic()-self.preview_time > 2:
                return self.serial, ("Waiting for camera frames", [], None)
            return self.serial, self.state

    def receive(self):
        retry = False
        startup_saved = False
        retry_at = 0.
        try:
            with self.changed:
                if self.closed:
                    return
                self.process = camera.start_capture(webcam=self.webcam)
            desk = None
            for code, frame in camera.packets(self.process):
                if code == camera.DESK:
                    desk = frame
                    continue
                if code not in (0, camera.PREVIEW):
                    desk = None
                    message = camera.STATUS[code]
                    if self.webcam is not None and code == camera.OPEN_FAILED:
                        message = "Webcam unavailable. Check Windows camera access and close other camera apps"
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
                        now = monotonic()
                        if not code:
                            stamp = datetime.now().astimezone()
                            self.pending = (self.generation, frame, now, stamp)
                            self.desk, desk = desk, None
                        if self.pending is None:
                            continue
                        self.display = (self.generation, frame, now, self.pending[1].shape)
                        self.changed.notify_all()
                    # The room saves event evidence only.
                    if self.webcam is not None and not code and not startup_saved and now >= retry_at:
                        retry_at = now + 5
                        try:
                            saved = SnapshotWriter(self.root).save(
                                frame, [Event("startup", "Camera startup")], now, stamp, "Live")
                            startup_saved = bool(saved) and all(path.is_file() for path in saved)
                        except OSError:
                            startup_saved = False
                        print("Startup snapshot saved" if startup_saved else
                              "Startup snapshot failed. Retrying in five seconds", flush=True)
        except Exception:
            pass
        if not self.closed:
            self.disconnect("Capture stopped. Restart the dashboard")
            if self.process:
                self.process.stdin.close()

    def scan_heads(self):
        session = None
        detector = heads.HeadDetector()
        side = 0
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.closed or self.pending is not None)
                if self.closed:
                    return
                generation, frame, now, _ = self.pending
            if session != generation:
                detector.previous.clear()
                session = generation
            # Substream frames are too small for reliable head proposals and
            # the extra scan costs CPU that the low-res path is meant to save.
            if frame.shape[1] < ANALYSIS_WIDTH:
                with self.changed:
                    self.changed.wait_for(lambda: self.closed or self.generation != generation,
                                          timeout=1.8)
                continue
            boxes = detector.scan(frame, side)
            with self.changed:
                if self.closed:
                    return
                if generation == self.generation:
                    self.heads[side] = now,frame.shape,boxes
                    side = 1-side
                    self.changed.wait_for(lambda: self.closed or self.generation!=generation,
                                          timeout=max(.8,1.8-(monotonic()-now)))

    def preview(self):
        last = None
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.closed or
                                      (self.display is not None and self.display is not last))
                if self.closed:
                    return
                last = self.display
                generation, frame, now, source_shape = last
                overlay = self.overlay
                scans = list(self.heads.values())
            labels = []
            status = "Connected"
            people = []
            unique = []
            for t,shape,boxes in sorted(scans,reverse=True):
                if source_shape==shape and now-t<5:
                    for box in boxes:
                        if not any(heads.same_head(box,b) for b in unique):
                            unique.append(box)
            shape = source_shape
            if self.webcam is None:
                frame = camera.limit_width(frame, camera.PREVIEW_WIDTH)
            scale = frame.shape[1] / shape[1]
            # Overlay freshness affects annotations only. The frame watchdog
            # in latest() and capture errors own the connection status.
            if overlay is not None and abs(now-overlay[0]) <= (8.0 if self.webcam is not None else 4.5) and shape == overlay[1]:
                _, _, marks, fight, labels, events, writer = overlay
                people = [b for b,label in marks if label!="phone"]
                if scale < 1:
                    def scaled(box):
                        return tuple(round(v*scale) for v in box)
                    marks = [(scaled(box), label) for box,label in marks]
                    events = [replace(e, person=scaled(e.person)) if e.person else e for e in events]
                else:
                    # Detection and evidence always use the original pixels.
                    frame = frame.copy()
                draw_marks(frame, marks, writer, events, now)
                if fight:
                    cv2.putText(frame, "Possible fight", (12, 32), 0, .8, (0,0,255), 2)
                elif any(event.category == "harassment" for event in events):
                    cv2.putText(frame, "Possible harassment", (12, 32), 0, .8, (0,140,255), 2)
            elif scale == 1 and unique:
                frame = frame.copy()
            partial = heads.extra_heads(people, unique)
            for x,y,w,h in partial:
                a,b,c,d = (round(v*scale) for v in (x,y,w,h))
                cv2.rectangle(frame,(a,b),(a+c,b+d),(70,210,90),2)
                cv2.putText(frame,"person",(a,max(13,b-4)),0,.42,(70,210,90),1,cv2.LINE_AA)
            quality = 76 if self.webcam is None else 83
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok:
                with self.changed:
                    if generation == self.generation and not self.closed:
                        self.preview_time = now
                        self.metrics.update(preview_width=frame.shape[1], preview_height=frame.shape[0],
                                            visible_people=len(people)+len(partial),
                                            partial_people=len(partial))
                        self.publish(status, labels, jpeg.tobytes())

    def analyze(self):
        session = last = None
        try:
            # Warm up while the recorder connects so early alerts can be processed.
            webcam = self.webcam is not None
            options = dict(track_max_age=4.5 if webcam else 4.0, confirmation_gap=1.8 if webcam else 3.0,
                           live=True, webcam=webcam)
            monitor = Monitor(**options)
            while True:
                with self.changed:
                    self.changed.wait_for(lambda: self.closed or
                                          (self.pending is not None and self.pending is not last))
                    if self.closed:
                        return
                    last = self.pending
                    generation, frame, now, stamp = last
                    desk = self.desk
                    hints = [box for t,shape,boxes in self.heads.values()
                             if shape == frame.shape and abs(now-t) < 5 for box in boxes]
                if session != generation:
                    if session is not None:
                        monitor = Monitor(**options)
                    writer = SnapshotWriter(self.root, crop_phone=not webcam)
                    session = generation
                    # Load models once, then skip frames from startup.
                    with self.changed:
                        if self.pending is not last:
                            continue
                started = monotonic()
                view, scale = analysis_view(frame) if self.webcam is None else (frame, 1.0)
                if self.webcam is None:
                    monitor.desk = desk
                    monitor.head_hints = [tuple(round(v*scale) for v in b) for b in hints]
                marks, fight = monitor.analyze(view, now)
                if scale != 1:
                    marks = [(restore_box(box, scale), label) for box, label in marks]
                    monitor.events = [
                        replace(event,
                                person=restore_box(event.person, scale) if event.person else None,
                                phones=tuple(restore_box(box, scale) for box in event.phones))
                        for event in monitor.events]
                labels = sorted({label for _,label in marks if label not in ("person","phone")})
                if fight:
                    labels.append("Possible fight")
                if any(event.category == "harassment" for event in monitor.events):
                    labels.append("Possible harassment")
                if generation != self.generation or self.closed:
                    continue
                eligible = {(e.category, e.track) for e in monitor.events
                            if writer.next_allowed.get((e.category, e.track), 0) <= now}
                saved = writer.save(frame, monitor.events, now, stamp, "Live")
                if len(saved) < len(eligible):
                    labels.append("Snapshot save failed")
                with self.changed:
                    if generation != self.generation or self.closed:
                        continue
                    self.metrics.update(people=sum(label != "phone" for _, label in marks),
                                        source_width=frame.shape[1], source_height=frame.shape[0],
                                        analysis_width=view.shape[1], analysis_height=view.shape[0],
                                        phones=sum(label=="phone" for _,label in marks),
                                        wrists=sum(int((k[9:11,2]>=.4).sum()) for k in monitor.poses.values()),
                                        candidates=monitor.candidate_count,
                                        verified_devices=len(monitor.last_devices),
                                        desk_scan=monitor.desk_stats,
                                        phone_rejections=monitor.handling.rejections,
                                        grips=sum(h[-1][1] is not None for h in monitor.handling.history.values()),
                                        computer_visible=bool(monitor.workspaces),
                                        motion_samples=len(monitor.activity.observations),
                                        motion_threshold=round(monitor.activity.threshold, 3),
                                        inference_ms=round(1000*(monotonic()-started)))
                    self.overlay = now, frame.shape, marks, fight, labels, tuple(monitor.events), writer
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
