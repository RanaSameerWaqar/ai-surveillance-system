"""Run one authorized recorder check without saving or displaying any image."""
from surveillance import camera
from surveillance.monitor import Monitor
from time import monotonic
from threading import Timer


def check():
    try:
        config = camera.load_camera()
    except ValueError:
        print(camera.STATUS[camera.INVALID])
        return 1
    if config is None:
        print("Camera disabled or private file missing")
        return 1
    print("Private configuration loaded")
    process = camera.start_capture(once=True)
    watchdog = Timer(30, process.kill)
    watchdog.start()
    try:
        for code, frame in camera.packets(process):
            if code == camera.CONNECTING:
                continue
            if code:
                if code == camera.OPEN_FAILED:
                    print("Recorder port reachable")
                print(camera.STATUS[code])
                return 1
            print("Recorder reachable. RTSP access accepted. Video frame decoded")
            Monitor(track_max_age=1.2).analyze(frame, monotonic())
            print("AI analysis passed")
            return 0
        print("Camera check stopped or timed out")
        return 1
    finally:
        watchdog.cancel()
        camera.shutdown(process)


if __name__ == "__main__":
    try:
        raise SystemExit(check())
    except Exception:
        print("Check failed. Verify camera settings, video support and AI models")
        raise SystemExit(1) from None
