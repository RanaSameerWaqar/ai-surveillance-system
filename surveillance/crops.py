# Parse command-line options and display usage help.
import argparse
# Exchange structured records as JSON.
import json
# Use scalar geometry and numeric checks.
import math
# Build portable filesystem paths.
from pathlib import Path
# Sanitize session names for safe filenames.
import re
# Measure elapsed time independently of calendar changes.
import time
# Separate network locations from paths and queries.
from urllib.parse import urlparse
# Generate independent session identifiers.
import uuid

# Use OpenCV image and video operations.
import cv2
# Use vectorized image and model calculations.
import numpy as np

# Reuse detection and tracking logic.
from .monitor import Monitor


# Estimate a head region from a person detection.
def proposed_head_crop(frame, person_box, top_fraction=.35, horizontal_padding=.1,
                       vertical_padding=.05):
    """Return a padded upper-person crop and its source-frame xywh box."""
    # Check that the source contains image pixels.
    if (
        not isinstance(frame, np.ndarray)
        or frame.size == 0
        or frame.ndim not in (2, 3)
    ):
        # Skip missing or malformed frames.
        return None
    # Validate the retained height and padding.
    if (
        top_fraction <= 0
        or top_fraction > 1
        or horizontal_padding < 0
        or vertical_padding < 0
    ):
        # Explain invalid geometry.
        raise ValueError("top_fraction must be in (0, 1] and padding non-negative")

    # Convert external box values defensively.
    try:
        # Keep fractional coordinates until rounding.
        box = np.asarray(person_box, dtype=np.float64)
    except (TypeError, ValueError):
        # Skip nonnumeric box values.
        return None
    # Require four finite coordinates.
    if box.shape != (4,) or not np.isfinite(box).all():
        # Ignore malformed detections.
        return None

    # Read origin and size.
    x, y, width, height = box
    # Reject inverted and flat rectangles.
    if width <= 0 or height <= 0:
        # Avoid empty slices.
        return None

    # Get source limits.
    frame_height, frame_width = frame.shape[:2]
    # Round the left edge outward.
    left = max(0, math.floor(x - horizontal_padding * width))
    # Leave space above the head.
    top = max(0, math.floor(y - vertical_padding * height))
    # Clip right padding to the image.
    right = min(frame_width, math.ceil(x + (1 + horizontal_padding) * width))
    # Retain only the upper body plus margin.
    bottom = min(
        frame_height,
        math.ceil(y + (top_fraction + vertical_padding) * height),
    )
    # Detect off-frame geometry after clipping.
    if right <= left or bottom <= top:
        # Avoid writing invalid images.
        return None

    # Slice rows before columns.
    crop = frame[top:bottom, left:right]
    # Confirm the slice contains pixels.
    if crop.size == 0:
        # Ignore a zero-sized crop.
        return None
    # Return both pixels and the exact source rectangle.
    return crop, [left, top, right - left, bottom - top]


# Extract a safe media identifier.
def _source_filename(source):
    # Separate stream components.
    parsed = urlparse(source)
    # Recognize network locations.
    if parsed.scheme and parsed.netloc:
        # Omit login details and query parameters.
        return Path(parsed.path).name or parsed.hostname or parsed.scheme
    # Keep the basename for local files.
    return Path(source).name or source


# Build a safe filename fragment.
def _safe_component(value):
    # Replace path separators and supply a fallback.
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "session"


# Export review crops independently of alert snapshots.
def extract_video(source, output_dir, session_id=None, sample_interval=1.0):
    # Accept paths and camera indices.
    source = str(source)
    # Require positive sampling intervals.
    if sample_interval <= 0:
        # Reject invalid sampling frequency.
        raise ValueError("sample_interval must be positive")

    # Create a session identifier when omitted.
    session_id = session_id or uuid.uuid4().hex
    # Sanitize only the filename representation.
    session_component = _safe_component(session_id)
    # Distinguish repeated runs in the same session.
    run_id = uuid.uuid4().hex[:8]
    # Normalize the destination path.
    output_dir = Path(output_dir)
    # Preserve earlier crops.
    output_dir.mkdir(parents=True, exist_ok=True)
    # Append metadata to a shared manifest.
    manifest_path = output_dir / "manifest.jsonl"

    if source.lower().startswith(("rtsp://", "rtsps://")):
        raise ValueError("For private RTSP input use .env.camera and Dashboard.cmd")
    # Convert decimal text to a camera index.
    capture_source = int(source) if source.isdecimal() else source
    # Open the source once.
    capture = cv2.VideoCapture(capture_source)
    # Check that the source is accessible.
    if not capture.isOpened():
        # Release failed handles.
        capture.release()
        # Explain the unavailable source.
        raise RuntimeError(f"Cannot open video source: {source}")

    # Guarantee capture cleanup.
    try:
        # Reuse the monitor's person detections.
        monitor = Monitor()
        # Request nominal source timing.
        fps = capture.get(cv2.CAP_PROP_FPS)
        # Handle missing or invalid timing metadata.
        if not math.isfinite(fps) or fps <= 0:
            # Supply a playback fallback.
            fps = 25.0
        # Keep source labels concise.
        source_filename = _source_filename(source)
        # Separate sampling times by temporary track.
        last_saved = {}
        # Count completed exports.
        saved = 0
        # Number frames from zero.
        frame_index = 0
        # Measure actual processing duration.
        started = time.monotonic()

        # Append one JSON object per saved crop.
        with manifest_path.open("a", encoding="utf-8") as manifest:
            # Read until the stream ends.
            while True:
                # Decode source pixels.
                ok, frame = capture.read()
                # Stop on exhausted input.
                if not ok:
                    # Leave the processing loop.
                    break

                # Convert frame number to seconds.
                timestamp = frame_index / fps
                # Discard device detections for this tool.
                people, _ = monitor.detect(frame)
                # Connect people across frames.
                track_ids = monitor.person_tracker.update(people, timestamp)

                # Process visible tracks independently.
                for person_box, track_id in zip(people, track_ids):
                    # Look up this person's previous crop.
                    previous = last_saved.get(track_id)
                    # Apply the requested interval.
                    if previous is not None and timestamp - previous < sample_interval:
                        # Allow other tracks to continue.
                        continue

                    # Compute the padded head proposal.
                    result = proposed_head_crop(frame, person_box)
                    # Handle invalid boxes gracefully.
                    if result is None:
                        # Skip unusable crops.
                        continue
                    # Retain both pixels and geometry.
                    crop, crop_box = result
                    # Identify the run, frame and track.
                    crop_filename = (
                        f"{session_component}_{run_id}_f{frame_index:08d}"
                        f"_t{track_id}.jpg"
                    )
                    # Place the image beside its manifest.
                    crop_path = output_dir / crop_filename
                    # Check the JPEG write result.
                    if not cv2.imwrite(str(crop_path), crop):
                        # Avoid recording an absent image.
                        raise OSError(f"Could not write crop: {crop_path}")

                    # Preserve full source dimensions.
                    frame_height, frame_width = frame.shape[:2]
                    # Record provenance and box coordinates.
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
                    # Write a complete JSON line.
                    manifest.write(json.dumps(record) + "\n")
                    # Flush metadata before advancing the timer.
                    manifest.flush()
                    # Record only successful captures.
                    last_saved[track_id] = timestamp
                    # Increment the export count.
                    saved += 1

                # Advance once per source frame.
                frame_index += 1
    finally:
        # Release even when storage fails.
        capture.release()

    # Detect an unreadable recording.
    if frame_index == 0:
        # Distinguish empty input from no detections.
        raise RuntimeError(f"No frames could be read from source: {source}")
    # Summarize the run for scripts.
    return {
        "session_id": session_id,
        "saved_crops": saved,
        "manifest_path": manifest_path,
        "elapsed_seconds": time.monotonic() - started,
    }


# Expose crop extraction on the command line.
def main():
    # Describe the output as proposals.
    parser = argparse.ArgumentParser(
        description="Save reviewable padded upper-person crops for annotation."
    )
    # Require the media source.
    parser.add_argument(
        "--source", required=True, help="Video path, camera index, or stream URL"
    )
    # Require an explicit output directory.
    parser.add_argument(
        "--output", required=True, help="Directory for crops and manifest.jsonl"
    )
    # Allow grouped annotation sessions.
    parser.add_argument("--session-id", help="Optional source/session identifier")
    # Control sampling per track.
    parser.add_argument(
        "--interval", type=float, default=1.0,
        help="Minimum seconds between crops from the same track (default: 1)",
    )
    # Read user settings.
    args = parser.parse_args()

    # Start extraction with validated arguments.
    result = extract_video(
        args.source, args.output, args.session_id, args.interval
    )
    # Display the number of saved crops and manifest location.
    print(
        f"Saved {result['saved_crops']} reviewable crops for session "
        f"{result['session_id']} to {result['manifest_path']}",
        flush=True,
    )


# Avoid running during import.
if __name__ == "__main__":
    # Invoke the command entry point.
    main()
