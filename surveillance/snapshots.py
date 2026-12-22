"""Save annotated review stills without modifying the frames used for inference."""
# Describe immutable snapshot requests.
from dataclasses import dataclass
# Handle calendar dates and precise time offsets.
from datetime import timedelta
# Use scalar geometry and numeric checks.
import math
# Build portable filesystem paths.
from pathlib import Path
# Access command arguments and process settings.
import sys
# Generate independent session identifiers.
from uuid import uuid4

# Use OpenCV image and video operations.
import cv2

# Share standard project directories.
from .paths import ROOT


# Automatic event categories.
CATEGORIES = ("phone_use", "smoking", "fighting", "harassment")


# Keep event data stable while saving.
@dataclass(frozen=True)
class Event:
    # Choose a destination folder.
    category: str
    # Retain the precise review message.
    label: str
    # Use a temporary track ID for person alerts.
    track: int | None = None
    # Record body coordinates in source pixels.
    person: tuple | None = None
    # Store associated devices only.
    phones: tuple = ()


# Validate the user-selected capture interval.
def positive_seconds(value):
    # Allow fractional seconds.
    seconds = float(value)
    # Reject zero, negative and nonfinite durations.
    if not math.isfinite(seconds) or seconds <= 0:
        # Stop invalid settings before opening a camera.
        raise ValueError("Cooldown must be a positive number of seconds")
    # Use seconds for both playback and live input.
    return seconds


# Separate calendar time from the cooldown clock.
def event_time(captured, video_seconds=None, recording_start=None):
    """Use the capture clock for live frames and the recording clock when known."""
    # Live input has no playback position.
    if video_seconds is None:
        # Preserve the local timezone offset.
        return captured, "Live"
    # Round playback position to milliseconds.
    position = timedelta(milliseconds=round(video_seconds * 1000))
    # Use original calendar time only when supplied.
    if recording_start is not None:
        # Handle recordings that cross midnight.
        return recording_start + position, f"Recorded | Video +{position}"
    # Clearly distinguish review time from recording time.
    return captured, f"Reviewed | Video +{position}"


# Render a standalone review image.
def annotate(frame, event, stamp, source, *, crop_phone=False):
    # Draw only this event's boxes. Other alerts get separate snapshots.
    picture = frame.copy()
    # Draw the person and associated devices in contrasting colors.
    for box, color in [(event.person, (0, 165, 255))] + [
            (box, (255, 210, 0)) for box in event.phones]:
        # Scene events have no person rectangle.
        if box is not None:
            # Read box dimensions in pixels.
            x, y, w, h = box
            # Use inclusive endpoints within the box.
            cv2.rectangle(picture, (x,y), (x+w-1,y+h-1), color, 3)
    if crop_phone and event.category == "phone_use" and event.person and event.phones:
        boxes = (event.person, *event.phones)
        left = max(0, min(b[0] for b in boxes))
        top = max(0, min(b[1] for b in boxes))
        right = max(b[0]+b[2] for b in boxes)
        bottom = max(b[1]+b[3] for b in boxes)
        picture = picture[top:bottom, left:right]
    # Put the caption above the image so it cannot cover the subject.
    who = "Scene" if event.track is None else f"Track {event.track}"
    # Show both event context and the time source.
    lines = [f"{event.label.upper()} | {who}", f"{stamp.isoformat(' ', timespec='seconds')} | {source}"]
    # Choose a portable OpenCV font.
    font = cv2.FONT_HERSHEY_SIMPLEX
    # Keep text legible across image widths.
    scale = min(1.2, max(.5, picture.shape[1]/1500))
    # Measure both caption lines before allocating space.
    sizes = [cv2.getTextSize(line, font, scale, 1)[0] for line in lines]
    # Leave vertical breathing room around each line.
    height = max(size[1] for size in sizes) + 16
    # Widen very small images to fit the timestamp.
    extra = max(0, max(size[0] for size in sizes) + 32 - picture.shape[1])
    # Reserve a dark caption strip above the source pixels.
    picture = cv2.copyMakeBorder(picture, height*2, 0, 0, extra,
                                 cv2.BORDER_CONSTANT, value=(34, 24, 18))
    # Lay out event and clock on separate lines.
    for row, line in enumerate(lines):
        # Use high contrast and antialiasing.
        cv2.putText(picture, line, (12, height*(row+1)-9), font, scale,
                    (255, 220, 100) if row == 0 else (255,255,255), 1, cv2.LINE_AA)
    # Return a complete image ready for JPEG encoding.
    return picture


# Own session-specific capture timers.
class SnapshotWriter:
    # Allow tests to use isolated temporary folders.
    def __init__(self, root=ROOT / "avidence", cooldown=60, *, crop_phone=False):
        self.crop_phone = crop_phone
        # Normalize path arguments.
        self.root = Path(root)
        # Validate direct API calls as well as CLI input.
        self.cooldown = positive_seconds(cooldown)
        # Index repeat deadlines by event and track.
        self.next_allowed = {}
        # Avoid filename collisions between sessions.
        self.session = uuid4().hex[:10]
        # Prepare every category before the first event.
        for category in CATEGORIES:
            # Keep any existing captures intact.
            (self.root / category).mkdir(parents=True, exist_ok=True)

    # Display active timers separately so concurrent events remain independent.
    def draw_timers(self, frame, events, now):
        # Stack captions per subject when two alerts occur together.
        rows = {}
        # Only show a countdown while the alert is still active.
        for event in events:
            # Round upward to avoid showing zero before a capture is allowed.
            remaining = math.ceil(self.next_allowed.get((event.category, event.track), now) - now)
            # Failed captures have no active timer.
            if remaining <= 0:
                continue
            # Keep the scene timer below the fight banner.
            x, y, w, h = event.person or (12, 36, 0, 24)
            # Move additional captions up one row.
            row = rows.get(event.track, 0)
            # Reserve this row for the current event.
            rows[event.track] = row + 1
            # Show the remaining seconds for this category.
            text = f"{event.category.replace('_', ' ')} | next photo {remaining}s"
            # Measure text to keep it within the frame.
            width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)[0][0]
            # Avoid clipping captions near the right edge.
            left = max(0, min(x, frame.shape[1]-width-8))
            # Position the timer near the bottom of the subject's box.
            bottom = max(18, min(frame.shape[0]-2, y+h-20*row))
            # Keep the clock legible on bright video.
            cv2.rectangle(frame, (left,bottom-18), (left+width+8,bottom), (30,24,18), -1)
            # Draw only on the preview after the JPEG has been written.
            cv2.putText(frame, text, (left+4,bottom-4), 0, .45, (255,255,255), 1, cv2.LINE_AA)

    # Process active events on every analyzed frame.
    def save(self, frame, events, now, stamp, source):
        # Playback time drives file cooldowns even if inference runs slower than real time.
        self.next_allowed = {key:end for key,end in self.next_allowed.items() if end > now}
        # Collect successful file paths for console output.
        saved = []
        # Check all concurrent alerts independently.
        for event in events:
            # Share one timer for scene-level fighting.
            key = (event.category, event.track)
            # Respect the previous successful capture.
            if key in self.next_allowed:
                # Skip only this alert during cooldown.
                continue
            # Include the temporary subject in the filename.
            who = "scene" if event.track is None else f"track-{event.track}"
            # Combine calendar time, session and elapsed seconds.
            name = f"{stamp:%Y-%m-%d_%H-%M-%S_%f}_{who}_{self.session}_{now:.3f}.jpg"
            # Route the image to its event folder.
            path = self.root / event.category / name
            # Use a sibling file for atomic publication.
            temp = path.with_suffix(".part")
            # Keep the monitor running after individual storage errors.
            try:
                # Create a private annotated copy.
                image = annotate(frame, event, stamp, source, crop_phone=self.crop_phone)
                # Preserve detail at high JPEG quality.
                ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 94])
                # Check encoder status before writing.
                if not ok:
                    # Use the same error path as a failed disk write.
                    raise OSError("JPEG encoding failed")
                # Publish only fully written files, including on Unicode Windows paths.
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.parent.resolve() != self.root.resolve() / event.category:
                    raise OSError("Invalid evidence directory")
                temp.write_bytes(data.tobytes())
                # Expose the finished JPEG atomically.
                temp.replace(path)
            except (OSError, cv2.error) as exc:
                # Report the failed path and reason.
                print(f"Could not save {path}: {exc}", file=sys.stderr)
                # Leave this key eligible for retry.
                continue
            # Start cooldown only after a successful save.
            self.next_allowed[key] = now + self.cooldown
            # Report only completed snapshots.
            saved.append(path)
        # Let the caller decide how to display successes.
        return saved
