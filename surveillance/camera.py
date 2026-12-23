"""Private recorder configuration and isolated OpenCV capture."""
from dataclasses import dataclass
from ipaddress import ip_address
import os
import re
import socket
import struct
import subprocess
import sys
from threading import Event, Thread
from time import monotonic
from urllib.parse import quote

# Load native libraries before starting the blocking Windows stdin watcher.
import cv2
import numpy as np

from .paths import ROOT

CONFIG = ROOT / ".env.camera"
HEADER = struct.Struct("!II")
# High bit of a frame width identifies a preview that is never eligible for AI.
PREVIEW = 1 << 31
DESK = 1 << 30


def desk_bounds(width, height):
    """SAP foreground workstation, normalized to the fixed recorder view."""
    return round(.135*width), round(.51*height), round(.47*width), height
CONNECTING, NETWORK, OPEN_FAILED, LOST, BUSY, INVALID = range(1, 7)
STATUS = {
    CONNECTING: "Connecting",
    NETWORK: "Recorder unreachable",
    OPEN_FAILED: "Stream unavailable. Check account, channel and codec",
    LOST: "Stream interrupted",
    BUSY: "Camera already in use by another dashboard or test",
    INVALID: "Check private camera settings",
}


@dataclass(frozen=True, repr=False)
class Camera:
    name: str
    host: str
    port: int
    url: str
    transport: str
    delay: int


def load_camera(path=CONFIG):
    """Parse literal values without shell expansion, interpolation or logging."""
    if not path.exists():
        return None
    try:
        settings = {}
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key in settings or not key.startswith("CAMERA_"):
                raise ValueError
            settings[key] = value
        enabled = settings["CAMERA_ENABLED"].strip().lower()
        if enabled == "false":
            return None
        host = settings["CAMERA_IP"]
        addr = ip_address(host)
        port = int(settings["CAMERA_PORT"])
        delay = int(settings["CAMERA_RECONNECT_DELAY"])
        transport = settings["CAMERA_TRANSPORT"].lower()
        channel = settings["CAMERA_CHANNEL"]
        pattern = settings["CAMERA_RTSP_PATH"]
        user, password = settings["CAMERA_USERNAME"], settings["CAMERA_PASSWORD"]
        name = settings["CAMERA_NAME"].strip()
        if (enabled != "true" or settings["CAMERA_PROTOCOL"].lower() != "rtsp"
                or transport not in ("tcp", "udp") or "%" in host
                or not 0 < port <= 65535 or not 1 <= delay <= 3600
                or not re.fullmatch(r"[1-9][0-9]{0,3}0[12]", channel)
                or not re.fullmatch(r"(/[A-Za-z0-9_-]+)+/\{channel\}", pattern)
                or not user or not password or not re.fullmatch(r"[\w ]{1,60}", name)
                or any(secret.casefold() in name.casefold() for secret in (user, password, host))):
            raise ValueError
        authority = f"[{addr}]" if addr.version == 6 else str(addr)
        auth = quote(user, safe="") + ":" + quote(password, safe="")
        url = f"rtsp://{auth}@{authority}:{port}" + pattern.replace("{channel}", channel)
        return Camera(name, host, port, url, transport, delay)
    except (KeyError, ValueError, OSError):
        raise ValueError(STATUS[INVALID]) from None


def acquire(lock):
    """One capture process per installation. OS releases the lock on exit."""
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


PREVIEW_WIDTH = 512
PREVIEW_FPS = 15
ROOM_WIDTH = 1280


def limit_width(frame, width):
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    return cv2.resize(frame, (width, max(1, round(h*width/w))), interpolation=cv2.INTER_LINEAR)


def capture(camera, stop, send, once=False, *, sample=False):
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;" + camera.transport
    timeout = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000]
    # Leave CPU capacity for hand and pose inference on the same laptop.
    if hasattr(cv2, "CAP_PROP_N_THREADS"):
        timeout.extend([cv2.CAP_PROP_N_THREADS, 1])
    failures = 0
    while not stop.is_set():
        send(CONNECTING)
        reason = NETWORK
        cap = None
        try:
            if once:
                with socket.create_connection((camera.host, camera.port), timeout=5):
                    pass
            reason = OPEN_FAILED
            cap = cv2.VideoCapture(camera.url, cv2.CAP_FFMPEG, timeout)
            if cap.isOpened():
                next_sample = 0.
                while not stop.is_set():
                    if sample:
                        # Drain compressed video, skipping BGR conversion for unused frames.
                        if not cap.grab():
                            break
                        now = monotonic()
                        if now < next_sample:
                            continue
                        # Keep a steady cadence across decoder jitter. Skip
                        # missed intervals instead of sending a catch-up burst.
                        period = 1 / PREVIEW_FPS
                        next_sample = max(next_sample + period, now + period * .5)
                        ok, frame = cap.retrieve()
                    else:
                        ok, frame = cap.read()
                    if not ok or frame is None or not frame.size:
                        break
                    send(0, frame)
                    if once:
                        return
                    failures = 0
                    reason = LOST
        except (cv2.error, OSError):
            pass
        finally:
            if cap is not None:
                cap.release()
        if stop.is_set():
            return
        send(reason)
        if once:
            return
        failures += 1
        stop.wait(min(3600, camera.delay * 2 ** min(6, failures - 1)))


def capture_webcam(index, stop, send, once=False):
    """Read the built-in camera without opening the recorder configuration."""
    while not stop.is_set():
        send(CONNECTING)
        stream = None
        reason = OPEN_FAILED
        try:
            # Use DirectShow for legacy HP imaging drivers that hang on MSMF.
            stream = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
            if stream.isOpened():
                # Some drivers negotiate a different resolution or frame rate.
                stream.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                next_frame = 0.
                while not stop.is_set():
                    ok, frame = stream.read()
                    if not ok or frame is None or not frame.size:
                        reason = LOST
                        break
                    now = monotonic()
                    if now < next_frame:
                        continue
                    next_frame = now + 1/15
                    h, w = frame.shape[:2]
                    if w > 640:
                        frame = cv2.resize(frame, (640, max(1, round(h*640/w))),
                                           interpolation=cv2.INTER_AREA)
                    send(0, frame)
                    if once:
                        return
        except cv2.error:
            reason = OPEN_FAILED
        finally:
            if stream is not None:
                stream.release()
        if once or stop.is_set():
            if not stop.is_set():
                send(reason)
            return
        send(reason)
        stop.wait(5)


def worker():
    # Only fixed status codes and raw BGR pixels cross the process boundary.
    out = sys.stdout.buffer
    next_full = 0.
    room = "--webcam" not in sys.argv and "--once" not in sys.argv
    cv2.setNumThreads(1)

    def send(code, frame=None):
        nonlocal next_full
        if frame is None:
            next_full = 0.
            out.write(HEADER.pack(0, code))
        else:
            now = monotonic()
            preview = room and now < next_full
            if room:
                if not preview and frame.shape[1] > ROOM_WIDTH:
                    # Send only the desk at native resolution, immediately
                    # before the matching analysis frame on the same pipe.
                    left,top,right,bottom = desk_bounds(frame.shape[1],frame.shape[0])
                    desk = np.ascontiguousarray(frame[top:bottom,left:right])
                    out.write(HEADER.pack(DESK | desk.shape[1], desk.shape[0]))
                    out.write(memoryview(desk).cast("B"))
                frame = limit_width(frame, PREVIEW_WIDTH if preview else ROOM_WIDTH)
                if not preview:
                    next_full = now + .85
            h, w = frame.shape[:2]
            if preview:
                w |= PREVIEW
            out.write(HEADER.pack(w, h))
            out.write(memoryview(frame).cast("B"))
        out.flush()

    stop = Event()
    def watch_parent():
        os.read(0, 1)
        stop.set()

    Thread(target=watch_parent, daemon=True).start()
    if "--webcam" in sys.argv:
        index = int(sys.argv[sys.argv.index("--webcam")+1])
        # A webcam must never contend for the SAP Room recorder lock.
        with (ROOT / f".webcam-{index}.lock").open("a+b") as lock:
            lock.seek(0)
            try:
                acquire(lock)
            except OSError:
                send(BUSY)
                return
            capture_webcam(index, stop, send, "--once" in sys.argv)
        return
    try:
        camera = load_camera()
        if camera is None:
            raise ValueError
    except ValueError:
        send(INVALID)
        return
    with (ROOT / ".camera.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            acquire(lock)
        except OSError:
            send(BUSY)
            return
        capture(camera, stop, send, "--once" in sys.argv, sample=room)


def start_capture(once=False, webcam=None):
    # FFmpeg can print the authenticated URL even on routine failures.
    args = [sys.executable, "-m", "surveillance.camera"]
    if webcam is not None:
        args.extend(["--webcam", str(webcam)])
    if once:
        args.append("--once")
    env = os.environ.copy()
    env.pop("FFREPORT", None)
    return subprocess.Popen(args, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)


def packets(process):
    while header := process.stdout.read(HEADER.size):
        width, height = HEADER.unpack(header)
        if not width:
            if height not in STATUS:
                raise ValueError
            yield height, None
            continue
        kind = width & (PREVIEW | DESK)
        width &= ~(PREVIEW | DESK)
        if kind == PREVIEW | DESK:
            raise ValueError
        if not (width and height) or width * height > 4096 * 2160:
            raise ValueError
        frame = np.empty((height, width, 3), dtype=np.uint8)
        if process.stdout.readinto(frame) != frame.nbytes:
            return
        yield kind, frame


def shutdown(process):
    process.stdin.close()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    process.stdout.close()


if __name__ == "__main__":
    worker()
