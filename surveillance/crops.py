import argparse
import json
import math
from pathlib import Path
import re
import time
from urllib.parse import urlparse
import uuid

import cv2
import numpy as np

from .monitor import Monitor


def proposed_head_crop(frame, person_box, top_fraction=.35, horizontal_padding=.1,
                       vertical_padding=.05):
    """Return a padded upper-person crop and its source-frame xywh box."""
    if (
        not isinstance(frame, np.ndarray)
        or frame.size == 0
        or frame.ndim not in (2, 3)
    ):
        return None
    if (
        top_fraction <= 0
        or top_fraction > 1
        or horizontal_padding < 0
        or vertical_padding < 0
    ):
        raise ValueError("top_fraction must be in (0, 1] and padding non-negative")

    try:
        box = np.asarray(person_box, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if box.shape != (4,) or not np.isfinite(box).all():
        return None

    x, y, width, height = box
    if width <= 0 or height <= 0:
        return None

    frame_height, frame_width = frame.shape[:2]
    left = max(0, math.floor(x - horizontal_padding * width))
    top = max(0, math.floor(y - vertical_padding * height))
    right = min(frame_width, math.ceil(x + (1 + horizontal_padding) * width))
    bottom = min(
        frame_height,
        math.ceil(y + (top_fraction + vertical_padding) * height),
    )
    if right <= left or bottom <= top:
        return None

    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return None
    return crop, [left, top, right - left, bottom - top]


def _source_filename(source):
    parsed = urlparse(source)
    if parsed.scheme and parsed.netloc:
        return Path(parsed.path).name or parsed.hostname or parsed.scheme
    return Path(source).name or source


def _safe_component(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "session"


def extract_video(source, output_dir, session_id=None, sample_interval=1.0):
    source = str(source)
    if sample_interval <= 0:
        raise ValueError("sample_interval must be positive")

    session_id = session_id or uuid.uuid4().hex
    session_component = _safe_component(session_id)
    run_id = uuid.uuid4().hex[:8]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"

    capture_source = int(source) if source.isdecimal() else source
    capture = cv2.VideoCapture(capture_source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot open video source: {source}")

    try:
        monitor = Monitor()
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        source_filename = _source_filename(source)
        last_saved = {}
        saved = 0
        frame_index = 0
        started = time.monotonic()

        with manifest_path.open("a", encoding="utf-8") as manifest:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                timestamp = frame_index / fps
                people, _ = monitor.detect(frame)
                track_ids = monitor.person_tracker.update(people, timestamp)

                for person_box, track_id in zip(people, track_ids):
                    previous = last_saved.get(track_id)
                    if previous is not None and timestamp - previous < sample_interval:
                        continue

                    result = proposed_head_crop(frame, person_box)
                    if result is None:
                        continue
                    crop, crop_box = result
                    crop_filename = (
                        f"{session_component}_{run_id}_f{frame_index:08d}"
                        f"_t{track_id}.jpg"
                    )
                    crop_path = output_dir / crop_filename
                    if not cv2.imwrite(str(crop_path), crop):
                        raise OSError(f"Could not write crop: {crop_path}")

                    frame_height, frame_width = frame.shape[:2]
                    record = {
                        "source_session_id": session_id,
                        "source_filename": source_filename,
                        "frame_index": frame_index,
                        "timestamp": timestamp,
                        "temporary_track_id": track_id,
                        "original_frame_dimensions": {
                            "width": frame_width,
                            "height": frame_height,
                        },
                        "person_bbox": [int(value) for value in person_box],
                        "crop_bbox": crop_box,
                        "crop_filename": crop_filename,
                    }
                    manifest.write(json.dumps(record) + "\n")
                    manifest.flush()
                    last_saved[track_id] = timestamp
                    saved += 1

                frame_index += 1
    finally:
        capture.release()

    if frame_index == 0:
        raise RuntimeError(f"No frames could be read from source: {source}")
    return {
        "session_id": session_id,
        "saved_crops": saved,
        "manifest_path": manifest_path,
        "elapsed_seconds": time.monotonic() - started,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Save reviewable padded upper-person crops for annotation."
    )
    parser.add_argument(
        "--source", required=True, help="Video path, camera index, or stream URL"
    )
    parser.add_argument(
        "--output", required=True, help="Directory for crops and manifest.jsonl"
    )
    parser.add_argument("--session-id", help="Optional source/session identifier")
    parser.add_argument(
        "--interval", type=float, default=1.0,
        help="Minimum seconds between crops from the same track (default: 1)",
    )
    args = parser.parse_args()

    result = extract_video(
        args.source, args.output, args.session_id, args.interval
    )
    print(
        f"Saved {result['saved_crops']} reviewable crops for session "
        f"{result['session_id']} to {result['manifest_path']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
