"""Run one authorized recorder check without saving or displaying any image."""
from tools.check_camera import check

if __name__ == "__main__":
    try:
        raise SystemExit(check())
    except Exception:
        print("Check failed. Verify camera settings, video support and AI models")
        raise SystemExit(1) from None
