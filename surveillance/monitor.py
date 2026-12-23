# Parse command-line options and display usage help.
import argparse
# Choose the Windows camera backend that opens the laptop webcam.
import os
# Keep a bounded rolling window.
from collections import deque
# Handle calendar dates and precise time offsets.
from datetime import datetime
# Use scalar geometry and numeric checks.
import math
# Build portable filesystem paths.
from pathlib import Path
# Measure elapsed time independently of calendar changes.
import time

# Use OpenCV image and video operations.
import cv2
# Use vectorized image and model calculations.
import numpy as np
# Share standard project directories.
from .paths import MODELS
# Verify candidate device patches.
from .phone import proposals, encode
# Use the shared phone detection helpers.
from . import phone
from .camera import desk_bounds
from .activity import (Activity, body_visible, hand_at_mouth, hand_distance, mouth_state,
                       room_visible, upper_scale)
# Prepare timestamped event captures.
from .snapshots import Event, SnapshotWriter, event_time, positive_seconds
# Reuse feature extraction and scoring helpers.
from .features import Encoder, score, temporal


# Square input required by NanoDet.
INPUT_SIZE = 416


# Prepare one frame and remember how to undo resizing.
def prepare_detector_input(frame):
    # Read source dimensions before adding padding.
    height, width = frame.shape[:2]
    # Fit both axes without stretching.
    scale = min(INPUT_SIZE / width, INPUT_SIZE / height)
    # Keep narrow images at least one pixel wide.
    resized_width = max(1, int(width * scale))
    # Protect extremely wide images too.
    resized_height = max(1, int(height * scale))
    # Center horizontally.
    pad_x = (INPUT_SIZE - resized_width) // 2
    # Center vertically.
    pad_y = (INPUT_SIZE - resized_height) // 2

    # Training channel means in pixel units.
    mean = np.array([103.53, 116.28, 123.675], dtype=np.float32)
    # Channel deviations used at inference.
    std = np.array([57.375, 57.12, 58.395], dtype=np.float32)
    # Convert BGR camera pixels to the expected RGB order.
    resized = cv2.cvtColor(
        cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2RGB,
    ).astype(np.float32)
    # Allocate black borders.
    letterboxed = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.float32)
    # Insert the scaled image without cropping.
    letterboxed[pad_y:pad_y+resized_height, pad_x:pad_x+resized_width] = resized
    # Standardize every channel.
    tensor = (letterboxed - mean) / std
    # Keep exact post-rounding scale factors for box recovery.
    return tensor, (resized_width / width, resized_height / height, pad_x, pad_y)


# Convert multiscale network predictions into source boxes.
def decode(outputs, width, height, threshold=.35, transform=None, phone_only=False):
    # Support callers that resize without padding.
    if transform is None:
        # Recover each axis independently.
        scale_x, scale_y = INPUT_SIZE / width, INPUT_SIZE / height
        # No borders to remove.
        pad_x, pad_y = 0, 0
    else:
        # Use the original letterbox geometry.
        scale_x, scale_y, pad_x, pad_y = transform
    # Match class and distance outputs by anchor count.
    layers = {a.shape[-2:]: a.reshape(a.shape[-2:]) for a in outputs}
    # COCO indices 0 and 67 represent people and phones.
    found = {67: []} if phone_only else {0: [], 67: []}
    # Visit each feature map.
    for (count, channels), classes in layers.items():
        # Only class maps have 80 columns.
        if channels != 80:
            # Read distance maps later through the matching key.
            continue
        # Recover square grid width.
        side = round(count ** .5)
        # Infer the stride closest to this scale.
        stride = min((8, 16, 32, 64), key=lambda s: abs(INPUT_SIZE/s - side))
        # Keep suppression independent between classes.
        for label, boxes in found.items():
            # Decode only candidates above the requested score.
            for i in np.flatnonzero(classes[:, label] >= threshold):
                # Each of four edges has eight possible distance bins.
                logits = layers[count, 32][i].reshape(4, 8)
                # Subtract the row maximum to stabilize exponentiation.
                p = np.exp(logits - logits.max(axis=1, keepdims=True))
                # Convert expected bin distances into pixels.
                l, t, r, b = (p @ np.arange(8)) / p.sum(axis=1) * stride
                # Locate the anchor column center.
                x = (i % side + .5) * stride - .5
                # Locate its row center.
                y = (i // side + .5) * stride - .5
                # Restrict the prediction to input bounds.
                box = np.clip([x-l, y-t, x+r, y+b], 0, INPUT_SIZE)
                # Undo padding and scaling before clipping to the camera frame.
                source_box = np.clip(
                    [(box[0]-pad_x)/scale_x, (box[1]-pad_y)/scale_y,
                     (box[2]-pad_x)/scale_x, (box[3]-pad_y)/scale_y],
                    [0, 0, 0, 0], [width, height, width, height])
                # Convert corners to pixel indices.
                x1, y1, x2, y2 = source_box.astype(int)
                # Keep width and height alongside confidence for suppression.
                boxes.append(([int(x1), int(y1), int(x2-x1), int(y2-y1)], float(classes[i,label])))
    # Check that a COCO class head was exported.
    if not any(k[1] == 80 for k in layers):
        # Show the actual output shapes for diagnosis.
        raise ValueError(f"Unexpected NanoDet outputs: {list(layers)}")
    # Keep one output list per requested class.
    result = []
    # Process different classes independently.
    for boxes in found.values():
        # Start with no surviving candidates.
        kept = []
        # Avoid calling OpenCV with empty inputs.
        if boxes:
            # Separate pixel rectangles from their scores.
            coords, scores = zip(*boxes)
            # Suppress boxes that cover the same object.
            for i in np.asarray(cv2.dnn.NMSBoxes(coords, scores, threshold, .5)).flatten():
                # Recover the selected rectangle.
                kept.append(coords[i])
        # Preserve even empty class lists.
        result.append(kept)
    # Keep the order requested by the caller.
    return result


# Check whether the device center lies near the upper body.
def near(person, phone):
    # Use the full person extent as the reference.
    x, y, w, h = person
    # Measure the visible phone rectangle.
    a, b, c, d = phone
    # Exclude the lowest fifth of the body.
    return x <= a+c/2 <= x+w and y <= b+d/2 <= y+.8*h


# Reject near ties between potential owners.
PHONE_MATCH_AMBIGUITY_MARGIN = .05


# Rank current people by normalized proximity.
def _phone_candidates(people, phone):
    # Use the horizontal midpoint of the device.
    center_x = phone[0] + phone[2] / 2
    # Use its vertical midpoint.
    center_y = phone[1] + phone[3] / 2
    # Collect eligible matches only.
    candidates = []
    # Keep indices aligned with current tracks.
    for index, person in enumerate(people):
        # Reject devices outside the upper body.
        if near(person, phone):
            # Scale distance by this person's dimensions.
            x, y, w, h = person
            # Measure squared distance to an upper torso reference.
            distance = (
                ((center_x - (x + w/2)) / max(1, w)) ** 2
                + ((center_y - (y + .4*h)) / max(1, h)) ** 2
            )
            # Keep the person index as a tie breaker.
            candidates.append((distance, index))
    # Nearest candidate comes first.
    return sorted(candidates)


# Return unique person boxes for the simple matching API.
def match_phones(people, phones):
    # Count each body once.
    matched = set()
    # Allow multiple devices in a frame.
    for phone in phones:
        # Find nearby bodies for this device.
        candidates = _phone_candidates(people, phone)
        # Ignore isolated phones.
        if candidates:
            # Make the winning rectangle hashable.
            matched.add(tuple(people[candidates[0][1]]))
    # Return the matched body boxes.
    return matched


# Associate each device with at most one temporary track.
def match_phone_tracks(
    people, phones, track_ids, ambiguity_margin=PHONE_MATCH_AMBIGUITY_MARGIN
):
    # Ensure each box has a corresponding track slot.
    if len(people) != len(track_ids):
        # Reject mismatched indexing before association.
        raise ValueError("Each current person detection must have a track ID")
    # A negative tolerance would accept ambiguous matches.
    if ambiguity_margin < 0:
        # Explain the valid range.
        raise ValueError("ambiguity_margin must be non-negative")

    # Map device indices to track IDs.
    owners = {}
    # Retain the device index for snapshot annotations.
    for phone_index, phone in enumerate(phones):
        # Discard candidates without a current track.
        candidates = [
            (distance, person_index)
            for distance, person_index in _phone_candidates(people, phone)
            if track_ids[person_index] is not None
        ]
        # Leave devices with no owner unassigned.
        if not candidates:
            # Move to the next device.
            continue
        # Compare the closest two distances before assigning.
        if (
            len(candidates) > 1
            and candidates[1][0] - candidates[0][0] <= ambiguity_margin
        ):
            # Avoid guessing between nearly equal candidates.
            continue
        # Store the unique nearest match.
        owners[phone_index] = track_ids[candidates[0][1]]
    # Expose only unambiguous assignments.
    return owners


# Measure intersection over union of two rectangles.
def overlap(a, b):
    # Read first box origin and dimensions.
    x, y, w, h = a
    # Read second box in the same coordinate system.
    u, v, r, s = b
    # Clamp disjoint edge lengths to zero.
    area = max(0, min(x+w, u+r)-max(x,u)) * max(0, min(y+h,v+s)-max(y,v))
    # Avoid dividing by zero for degenerate boxes.
    return area / max(1, w*h+r*s-area)


def verified_pose_people(poses, phones=()):
    """Preserve deduplicated verified poses and ignore unmatched NanoDet boxes."""
    verified = [box for box, points in poses if body_visible(box, points)]
    matched = []
    for box in verified:
        if any(overlap(box, phone) > .42 for phone in phones):
            continue
        if all(overlap(box, other) < .3 for other in matched):
            matched.append(box)
    return matched


def webcam_upper_body(box, points, width, height):
    """Allow a close seated user whose hands are cropped below the camera."""
    x, y, w, h = box
    if points.shape != (17, 3) or w < .32*width or y+h < .88*height:
        return False
    px, py, confidence = points.T
    visible = ((confidence >= .45) & (px >= x) & (px <= x+w)
               & (py >= y) & (py <= y+h))
    # Laptop framing often keeps the face and shoulders while wrists sit
    # below the image. Hands can still appear later for phone or smoking.
    if not visible[5:7].all():
        return False
    span = abs(px[5]-px[6])
    if span < .22*w or abs(py[5]-py[6]) > .55*span:
        return False
    face = visible[:5] & (py[:5] < py[5:7].mean()-.08*span)
    return np.count_nonzero(face) >= 2


def unique_poses(poses, threshold=.45):
    """Keep the larger pose when two boxes cover the same person."""
    kept = []
    for box, points in sorted(poses, key=lambda item: -(item[0][2] * item[0][3])):
        if all(overlap(box, other) < threshold for other, _ in kept):
            kept.append((box, points))
    return kept


def room_tiles(width, height):
    """Four overlapping main-stream windows so distant desks stay large enough."""
    tile_w, tile_h = round(.58*width), round(.62*height)
    return (
        (0, 0, tile_w, tile_h),
        (width-tile_w, 0, tile_w, tile_h),
        (0, height-tile_h, tile_w, tile_h),
        (width-tile_w, height-tile_h, tile_w, tile_h),
    )


def room_poses(net, frame, poses, index):
    """Refine distant people in overlapping room sections on each live pass."""
    h, w = frame.shape[:2]
    # Webcams and close-up scenes do not benefit from splitting the view.
    if w < 1280 or (poses and all(b[2] > .30*w for b,_ in poses)):
        return poses
    tiles = room_tiles(w, h)
    # Two tiles per pass keep main-stream CPU bounded while covering the room.
    chosen = (tiles[index % 4], tiles[(index + 2) % 4])
    result = list(poses)
    for left, top, width, height in chosen:
        tile = frame[top:top+height, left:left+width]
        for local, points in phone.infer(net, phone.blob(tile), pose=True, min_score=.38):
            # Discard fragments cut through by an internal tile edge.
            x,y,bw,bh = local
            if ((left and x < 3) or (left+width < w and x+bw >= width-3)
                    or (top and y < 3) or (top+height < h and y+bh >= height-3)):
                continue
            if not room_visible(local, points):
                continue
            box = [x+left,y+top,bw,bh]
            points = points.copy()
            points[:,:2] += [left,top]
            # Prefer the clearer pair of wrists when views cover the same body.
            best = max(range(len(result)), key=lambda i: overlap(box,result[i][0]), default=None)
            if best is None or overlap(box,result[best][0]) < .28:
                result.append((box,points))
            elif points[9:11,2].sum() > result[best][1][9:11,2].sum():
                result[best] = (box,points)
    return result


def crop_pose(net, frame, box):
    """Run pose on one person crop and map landmarks back to the frame."""
    h, w = frame.shape[:2]
    x, y, bw, bh = [int(v) for v in box]
    pad = max(10, round(.18 * max(bw, bh)))
    x1, y1 = max(0, x-pad), max(0, y-pad)
    x2, y2 = min(w, x+bw+pad), min(h, y+bh+pad)
    crop = frame[y1:y2, x1:x2]
    if min(crop.shape[:2]) < 32:
        return None
    found = phone.infer(net, phone.blob(crop), pose=True, min_score=.30)
    if not found:
        return None
    local, points = max(found, key=lambda item: item[0][2] * item[0][3])
    mapped = [local[0]+x1, local[1]+y1, local[2], local[3]]
    points = points.copy()
    points[:, :2] += [x1, y1]
    if overlap(mapped, box) < .20 and overlap(box, mapped) < .20:
        return None
    return mapped, points


def room_devices(net, frame, index, workspaces=None, drinks=None, people=None,
                 person_cutoff=.35):
    """Search the current analysis tiles for people and phones missed in the full frame."""
    h, w = frame.shape[:2]
    if w < 1280:
        return []
    tiles = room_tiles(w, h)
    found = []
    for left, top, width, height in (tiles[index % 4], tiles[(index + 2) % 4]):
        tile = frame[top:top+height, left:left+width]
        local_workspaces, local_drinks, local_people = [], [], []
        for box, confidence in phone.infer(net, phone.blob(tile),
                                           workspaces=local_workspaces, drinks=local_drinks,
                                           people=local_people, person_cutoff=person_cutoff):
            mapped = [box[0]+left, box[1]+top, box[2], box[3]]
            found.append((mapped, confidence))
        if people is not None:
            people.extend([a+left, b+top, c, d] for a,b,c,d in local_people)
        if workspaces is not None:
            workspaces.extend((a+left, b+top, c, d) for a,b,c,d in local_workspaces)
        if drinks is not None:
            drinks.extend((a+left, b+top, c, d) for a,b,c,d in local_drinks)
    return found


# Follow people by motion and overlap within this session.
class PersonTracker:
    # Configure track lifetime and allowed motion.
    def __init__(self, max_age=.6, max_center_distance=.75):
        # Require a nonnegative lifetime.
        if max_age < 0:
            # Report invalid expiry settings early.
            raise ValueError("max_age must be non-negative")
        # Check the movement gate.
        if max_center_distance < 0:
            # Disallow a negative displacement tolerance.
            raise ValueError("max_center_distance must be non-negative")
        # Remember how long missed tracks can return.
        self.max_age = max_age
        # Use body size units for allowed motion.
        self.max_center_distance = max_center_distance
        # Store last box and detection time per ID.
        self.tracks = {}
        # Reserve zero by numbering from one.
        self.next_id = 1

    # Compare body centers independent of image resolution.
    @staticmethod
    def _center_distance(previous, current):
        # Read the previous detection.
        x, y, w, h = previous
        # Read the incoming detection.
        a, b, c, d = current
        # Compute the old horizontal center.
        center_x = x + w / 2
        # Compute the old vertical center.
        center_y = y + h / 2
        # Compute the new horizontal center.
        next_center_x = a + c / 2
        # Compute the new vertical center.
        next_center_y = b + d / 2
        # Average both characteristic body sizes.
        scale = (
            math.sqrt(max(1, w * h)) + math.sqrt(max(1, c * d))
        ) / 2
        # Normalize pixel motion by typical body size.
        return math.hypot(center_x - next_center_x, center_y - next_center_y) / scale

    # Associate current detections and retire stale tracks.
    def update(self, boxes, now):
        # Iterate over a copy because stale entries are removed.
        for track_id, (_, last_seen) in list(self.tracks.items()):
            # Check elapsed seconds since the last sighting.
            if now - last_seen > self.max_age:
                # Stop matching this expired identity.
                del self.tracks[track_id]

        # Accumulate plausible track and box pairs.
        candidates = []
        # Compare each retained track.
        for track_id, (previous, _) in self.tracks.items():
            # Consider each incoming box.
            for index, box in enumerate(boxes):
                # Measure displacement since the previous sighting.
                movement = self._center_distance(previous, box)
                # Reject implausibly large jumps.
                if movement <= self.max_center_distance:
                    # Penalize both motion and loss of overlap.
                    cost = 1 - overlap(previous, box) + movement
                    # Keep indices alongside the pairing cost.
                    candidates.append((cost, track_id, index))

        # Map detection positions to selected IDs.
        assignments = {}
        # Prevent one track from claiming two people.
        used_tracks = set()
        # Prevent two tracks from claiming one box.
        used_detections = set()
        # Consider lower cost pairings first.
        for _, track_id, index in sorted(candidates):
            # Require both sides to remain free.
            if track_id not in used_tracks and index not in used_detections:
                # Bind this detection to the track.
                assignments[index] = track_id
                # Mark this ID as assigned.
                used_tracks.add(track_id)
                # Mark this box as assigned.
                used_detections.add(index)

        # Return IDs in original box order.
        track_ids = []
        # Process new and continuing detections together.
        for index, box in enumerate(boxes):
            # Look up a previously matched ID.
            track_id = assignments.get(index)
            # Unmatched detections start fresh tracks.
            if track_id is None:
                # Allocate the next unused number.
                track_id = self.next_id
                # Avoid reusing expired IDs.
                self.next_id += 1
            # Refresh the last known coordinates and time.
            self.tracks[track_id] = (tuple(box), now)
            # Align this ID with the current person.
            track_ids.append(track_id)
        # Expose only tracks present in this frame.
        return track_ids


# Require persistent visual evidence before raising alerts.
class Confirmation:
    # Start with no confirmation history.
    def __init__(self, max_gap=.6):
        self.max_gap = max_gap
        # Keep boxes and their observation windows.
        self.previous = []

    # Advance a single alert type by one frame.
    def update(self, boxes, now):
        # Build the next frame's history.
        pending = []
        # Deduplicate confirmed boxes.
        confirmed = set()
        # Consider each candidate independently.
        for box in boxes:
            # Find the strongest overlap with the previous frame.
            match = max(self.previous, key=lambda p: overlap(p[0], box), default=None)
            # Default to a new observation streak.
            since, hits = now, 1
            # Require spatial agreement and a short time gap.
            if match and overlap(match[0], box) >= .5 and now - match[1] <= self.max_gap:
                # Consume a previous match only once.
                self.previous.remove(match)
                # Continue the original streak.
                since, hits = match[2], match[3] + 1
            # Save both first and latest observation times.
            pending.append((box, now, since, hits))
            # Reject isolated detections and short bursts.
            if hits >= 3 and now - since >= .4:
                # Use immutable coordinates for membership checks.
                confirmed.add(tuple(box))
        # Discard streaks that were not observed again.
        self.previous = pending
        # Expose confirmed boxes to the alert logic.
        return confirmed


# Own the networks and state for one input source.
class Monitor:
    # Keep trackers isolated between monitor sessions.
    def __init__(self, track_max_age=.6, confirmation_gap=.6, live=False, webcam=False):
        self.webcam = webcam
        self.confirmation_gap = confirmation_gap
        self.activity = Activity(confirmation_gap)
        self.poses = {}
        # Try the primary NanoDet export first.
        try:
            # Load the detector once per session.
            self.detector = cv2.dnn.readNet(str(MODELS / "detector.onnx"))
        except cv2.error:
            # Use the local mirror if OpenCV rejects the primary file.
            self.detector = cv2.dnn.readNet(str(MODELS / "test.onnx"))
        # Store optional behavior classifiers by task.
        self.models = {}
        # Default to object detection without crop scoring.
        self.phone_model = None
        # Check for the optional phone weights.
        phone_path = MODELS / "phone.npz"
        room_path = MODELS / "phone_room.npz"
        if live and not webcam and room_path.is_file():
            phone_path = room_path
        if phone_path.exists():
            # Open the local archive without keeping a handle.
            with np.load(phone_path) as data:
                # Retain arrays after the archive closes.
                self.phone_model = dict(data)
            # Show that phone verification is active.
            print("Phone classifier loaded", phone_path.name, flush=True)
        # Load the two independent behavior models.
        for task in ("smoking", "fight"):
            # Allow partial installations.
            if (MODELS / (task + ".npz")).exists():
                # Read numeric model arrays.
                with np.load(MODELS / (task + ".npz")) as data:
                    # Index parameters by their behavior.
                    self.models[task] = dict(data)
                # Confirm the active task.
                print(task, "loaded", flush=True)
            else:
                # Identify missing classifiers explicitly.
                print(task, "disabled, missing trained weights")
        # Share MobileNet between phone and behavior tasks.
        self.encoder = Encoder() if self.models or self.phone_model is not None else None
        # Limit temporal features to the latest five samples.
        self.sequence = deque(maxlen=5)
        # Permit sampling the first frame.
        self.last = -1
        # Keep smoking streaks separate.
        self.smoking = Confirmation(confirmation_gap)
        # Confirm fallback person detections independently of smoking evidence.
        self.fallback_people = Confirmation(confirmation_gap)
        # Keep phone handling history per person.
        self.handling = phone.Handling(track_max_age if live else confirmation_gap,
                                       window=5 if live else 4, webcam=webcam,
                                       room=live and not webcam)
        self.last_devices = []
        self.workspaces = []
        self.drinks = []
        self.scan_index = 0
        self.candidate_count = 0
        self.analysis_index = 0
        self.head_hints = []
        self.desk = None
        self.desk_stats = {}
        self.paired = set()
        self.follow_hands = []
        self.nano_until = 0
        self.live = live
        # Assign temporary IDs for this camera.
        self.person_tracker = PersonTracker(max_age=track_max_age)
        # Hold only the current frame's snapshot requests.
        self.events = []
        # Allow operation without auxiliary networks.
        self.aux = None
        # Keep pose verification independent from object/device logic.
        self.pose_net = None
        # Use matching object and pose exports.
        paths = [MODELS / name for name in ("yolo11n.onnx", "yolo11n-pose.onnx")]
        # Enable this pair only when both files exist.
        if all(p.exists() for p in paths):
            # Load the auxiliary models once.
            try:
                if live:
                    from .inference import camera_networks
                    self.aux = camera_networks(paths)
                else:
                    self.aux = tuple(cv2.dnn.readNet(str(p)) for p in paths)
                self.pose_net = self.aux[1]
            except (cv2.error, OSError, RuntimeError, ValueError):
                self.aux = None
                self.pose_net = None
        if self.pose_net is None:
            # Load pose-only verification without enabling object devices.
            pose_path = MODELS / "yolo11n-pose.onnx"
            if pose_path.exists():
                try:
                    if live:
                        from .inference import camera_networks
                        self.pose_net = camera_networks((pose_path,))[0]
                    else:
                        self.pose_net = cv2.dnn.readNet(str(pose_path))
                except (cv2.error, OSError, RuntimeError, ValueError):
                    self.pose_net = None
        if not self.aux and self.pose_net is None:
            # Explain how to restore pose checks.
            print("Auxiliary phone detection disabled. Run python -m tools.phone_models")

    def _scan_desk(self, width, height, poses):
        """Map the native desk view back to the matching room frame."""
        left,top,right,bottom = desk_bounds(width,height)
        sy = (bottom-top)/self.desk.shape[0]
        sx = (right-left)/self.desk.shape[1]
        def mapped(box):
            x,y,w,h = box
            return [left+round(x*sx),top+round(y*sy),round(w*sx),round(h*sy)]

        inputs = phone.blob(self.desk)
        found = phone.infer(self.aux[0],inputs,min_score=.13)
        devices = [(mapped(box),score) for box,score in found]
        recovered = 0
        for local, landmarks in phone.infer(self.aux[1],inputs,pose=True,min_score=.28):
            box = mapped(local)
            points = landmarks.copy()
            points[:,:2] = points[:,:2]*[sx,sy]+[left,top]
            if not room_visible(box,points) or max(points[9:11,2]) < .55:
                continue
            # Keep the strongest wrist pair for the same shoulders. Overlapping
            # boxes from the adjacent chair must not steal this pose.
            shoulders = points[5:7,:2].mean(axis=0)
            same = [i for i,(b,k) in enumerate(poses) if overlap(b,box) > .20 and
                    np.linalg.norm(k[5:7,:2].mean(axis=0)-shoulders) < .48*upper_scale(points)]
            if same:
                i = max(same,key=lambda i:overlap(poses[i][0],box))
                if np.sum(points[9:11,2]) > np.sum(poses[i][1][9:11,2]):
                    poses[i] = (box,points)
            else:
                poses.append((box,points))
            recovered += 1
        self.desk_stats = dict(width=self.desk.shape[1], poses=recovered, phones=len(devices))
        return devices

    # Run object detection without saving any images.
    def detect(self, frame):
        # Keep the original frame dimensions.
        h, w = frame.shape[:2]
        self.workspaces = []
        self.drinks = []
        poses, devices, zoom = [], [], []
        self.paired.clear()
        self.desk_stats = {}
        yolo_people = []
        pose_inference_failed = False
        if self.aux:
            inputs = phone.blob(frame)
            devices = phone.infer(self.aux[0], inputs, workspaces=self.workspaces,
                                  drinks=self.drinks, people=yolo_people)
            raw_poses = phone.infer(self.aux[1], inputs, pose=True)
            poses = [(b,k) for b,k in raw_poses
                     if body_visible(b,k) or (self.webcam and webcam_upper_body(b,k,w,h))
                     or (self.live and not self.webcam and room_visible(b,k))]
            # Cropped torsos can hide the face and shoulders. Keep the pose when
            # pretrained YOLO11n also marks the same body as a person.
            for box, points in raw_poses:
                if any(overlap(box, other) > .30 for other,_ in poses):
                    continue
                if any(overlap(box, person) > .30 for person in yolo_people):
                    poses.append((box, points))
            if self.live:
                poses = room_poses(self.aux[1], frame, poses, self.analysis_index)
                if not self.webcam and w >= 1280:
                    # Use one overlapping tile pair per pass. Never recycle old
                    # wrist coordinates as fresh observations for event voting.
                    devices.extend(room_devices(self.aux[0], frame, self.analysis_index,
                                                self.workspaces, self.drinks, yolo_people,
                                                person_cutoff=.35))
                    poses = unique_poses(poses, threshold=.45)
                    # Preserve a seated pose supported by the person detector
                    # even when the occupant faces away from the camera.
                    poses = [(box, points) for box, points in poses
                             if body_visible(box, points)
                             or np.count_nonzero(points[:5, 2] >= .40) >= 2
                             or (room_visible(box, points) and any(
                                 overlap(box, p) > .30 for p in yolo_people))]
                    # Recover one missing body per pass before evaluating grips.
                    # Multiple overlapping person anchors must not each run a network.
                    missing = []
                    for box in yolo_people:
                        if (all(overlap(box, b) <= .30 for b,_ in poses)
                                and all(overlap(box,b) <= .30 for b in missing)):
                            missing.append(box)
                    # A head scan only proposes a crop. Require a fresh pose
                    # and wrists from the current pixels before assigning it.
                    hints = [head for head in self.head_hints if not any(
                        a <= head[0]+head[2]/2 <= a+c and b <= head[1]+head[3]/2 <= b+d
                        for (a,b,c,d),k in poses if min(k[9:11,2]) >= .45)]
                    if self.desk is not None:
                        zoom.extend(self._scan_desk(w,h,poses))
                    if self.desk is not None and self.analysis_index % 2:
                        # Reserve alternate passes for the native desk crop.
                        hints, missing = [], []
                    if hints and (not missing or self.follow_hands or self.analysis_index % 2 == 0):
                        hints.sort(key=lambda b: -b[2]*b[3])
                        x,y,bw,bh = hints[(self.analysis_index//6) % len(hints)]
                        if self.follow_hands:
                            x,y,bw,bh = min(hints, key=lambda b: min(
                                np.linalg.norm(pt-[b[0]+b[2]/2,b[1]+b[3]]) for pt in self.follow_hands))
                        left,top = max(0,x-bw), max(0,y-bh//2)
                        region = [left,top,min(w,x+2*bw)-left,min(h,y+3*bh)-top]
                        recovered = crop_pose(self.aux[1],frame,region)
                        if recovered and room_visible(*recovered):
                            (a,b,c,d),k = recovered
                            if (a <= x+bw/2 <= a+c and b <= y+bh/2 <= b+.75*d
                                    and min(k[9:11,2]) >= .45):
                                poses = [(bb,p) for bb,p in poses if overlap(bb,recovered[0]) < .3]
                                poses.append(recovered)
                    elif missing:
                        box = missing[self.analysis_index % len(missing)]
                        recovered = crop_pose(self.aux[1], frame, box)
                        if recovered and room_visible(*recovered):
                            poses.append((box, recovered[1]))
            # Search other people's hands even if a phone is already visible on a desk.
            search = [(b,k) for b,k in poses if not any(
                confidence >= .55 and hand_distance(k,box) < .24
                for box,confidence in devices)]
            if search:
                room = self.live and not self.webcam
                if room:
                    search = [(b,k) for b,k in search if not phone.using_computer(k,self.workspaces)
                              or min(k[9:11,2]) >= .55]
                offset = 0 if room else (self.scan_index//4) % len(search)
                zoom.extend(phone.hand_devices(self.aux[0], frame, search[offset:]+search[:offset],
                                               scored=True, room_pass=self.scan_index if room else None))
                self.scan_index += 1
            if self.webcam:
                zoom.extend(self._webcam_face_phones(frame, poses))
            elif self.live and w >= 1280:
                zoom.extend(self._room_face_phones(frame, poses, limit=1 if w <= 1280 else 3))
                # Use the spare crop on a chest with visible hands. A pose
                # without wrists cannot qualify for evidence.
                chests = [b for b,k in search if any(
                    conf >= .45 and abs(y-k[5:7,1].mean()) <= .70*upper_scale(k)
                    for _,y,conf in k[9:11])]
                pairs = [k for _,k in poses if min(k[9:11,2]) >= .55
                         and .15*upper_scale(k) < np.linalg.norm(k[9,:2]-k[10,:2]) < 1.4*upper_scale(k)]
                # Spend the existing crop budget on a raised single hand
                # when the opposite arm is hidden by another seated person.
                single = [(b,k) for b,k in search if min(k[9:11,2]) < .45 and any(
                    k[i,2] >= .6 and k[i-2,2] >= .45 and
                    k[i,1] < k[i-2,1]-.15*upper_scale(k) for i in (9,10))]
                if single and self.analysis_index % 2 == 0:
                    single.sort(key=lambda item: -upper_scale(item[1]))
                    b,k = single[(self.analysis_index//6) % len(single)]
                    zoom.extend(self._person_box_phones(frame,[b],limit=1))
                elif pairs:
                    pairs.sort(key=lambda k: -upper_scale(k))
                    k = pairs[(self.analysis_index//4) % len(pairs)]
                    if self.follow_hands:
                        def proximity(points):
                            center = points[9:11,:2].mean(axis=0)
                            return min(np.linalg.norm(center-pt) for pt in self.follow_hands)/upper_scale(points)
                        nearby = min(pairs,key=proximity)
                        if proximity(nearby) < .85:
                            k = nearby
                    zoom.extend(self._paired_devices(frame,k))
                elif chests and not zoom:
                    chests.sort(key=lambda b:b[0])
                    index = (self.analysis_index//3) % len(chests)
                    zoom.extend(self._person_box_phones(frame, [chests[index]], limit=1))
        elif self.pose_net is not None:
            inputs = phone.blob(frame)
            try:
                poses = [(b,k) for b,k in phone.infer(self.pose_net, inputs, pose=True)
                         if body_visible(b,k)]
            except Exception:
                poses = []
                pose_inference_failed = True
            else:
                pose_inference_failed = False

        people, nano, weak = [], [], []
        self.analysis_index += 1
        # Keep checking a fallback hit long enough to confirm the same device.
        if (not self.aux or not self.live or self.analysis_index <= self.nano_until
                or (not (devices or zoom) and self.analysis_index%3 == 1)):
            x, transform = prepare_detector_input(frame)
            self.detector.setInput(cv2.dnn.blobFromImage(x))
            outputs = self.detector.forward(self.detector.getUnconnectedOutLayersNames())
            people, nano = decode(outputs, w, h, transform=transform)
            if self.phone_model is not None and not (nano or devices or zoom):
                weak = proposals(outputs,w,h,transform)
                if self.aux and self.live:
                    # Prioritize likely hands when the CPU cannot check every proposal.
                    weak.sort(key=lambda b:min((hand_distance(k,b) for _,k in poses),
                                                default=float("inf")))
                    weak = weak[:2]

        self.candidate_count = len(devices)+len(zoom)+len(weak)+len(nano)
        # Keep confident objects and independent corroboration. A very weak
        # NanoDet proposal alone cannot identify a device in a pose session.
        accepted, uncertain = [], []
        for box, confidence in sorted(devices+zoom, key=lambda item:-item[1]):
            if phone.on_computer(box,self.workspaces):
                continue
            both = any(overlap(box,b)>.35 for b,_ in devices) and any(
                overlap(box,b)>.35 for b,_ in zoom)
            if self.live and not self.webcam and any(
                    (confidence >= .60 or (both and confidence >= .35)
                     or (confidence >= .45 and not phone.using_computer(k,self.workspaces)
                         and phone.angled_support(k,box)))
                    and phone.paired_hold(k,box,self.workspaces) for _,k in poses):
                self.paired.add(tuple(box))
                accepted.append(box)
                continue
            # An independently detected device with a gripping hand can pass
            # near the face even when the crop classifier sees mostly skin.
            grips = [phone.grip(k,box,room=self.live and not self.webcam) for _,k in poses]
            held = any(g is not None and g.held for g in grips)
            ear_hold = self.live and held and confidence >= .22
            in_person = self.live and any(
                person[0] <= box[0]+box[2]/2 <= person[0]+person[2]
                and person[1] <= box[1]+box[3]/2 <= person[1]+person[3]
                for person in [b for b,_ in poses] + yolo_people)
            if phone.near_face(box,poses) and not (held and (both or confidence >= .5 or ear_hold)):
                # Verify close face and hand crops independently, even at high confidence.
                uncertain.append(box)
            elif (confidence >= .55 or both or any(overlap(box,b)>.35 for b in nano)
                  or (confidence >= .35 and any(g is not None for g in grips))
                  or ear_hold or (self.webcam and in_person and confidence >= .16)):
                accepted.append(box)
            else:
                uncertain.append(box)
        if self.aux:
            uncertain.extend(nano)
        else:
            accepted.extend(nano)
        uncertain.extend(weak)
        if uncertain and self.phone_model is not None:
            check = [b for b in uncertain if not phone.on_computer(b,self.workspaces)
                     and not any(overlap(b,a)>.3 for a in accepted)][:5]
            if check:
                features = encode(self.encoder.net,frame,check)
                scores = features @ self.phone_model["weights"] + self.phone_model["bias"]
                for value,box in sorted(zip(scores,check),key=lambda item:-item[0]):
                    threshold = self.phone_model["threshold"]
                    if box in weak and self.aux and not any(phone.grip(k,box) for _,k in poses):
                        threshold = max(2., threshold)
                    if value >= threshold:
                        accepted.append(box)
        phones = []
        for box in accepted:
            if self.webcam and any(phone.mouth_stick(k, box) or
                                   (phone.near_mouth(k, box) and hand_at_mouth(frame, k))
                                   for _, k in poses):
                continue
            if all(overlap(box,other)<.3 for other in phones):
                phones.append(box)
        if any(b in nano or b in weak for b in phones):
            self.nano_until = self.analysis_index+3
        pose_map = {tuple(b): k for b,k in poses}
        self.poses = pose_map
        if self.aux:
            # Pose is the primary person model. Add a pretrained YOLO11n person
            # when landmarks are hidden, including live CCTV and webcam frames.
            people = [b for b,_ in poses]
            for box in ([] if self.live and not self.webcam and w >= 1280 else yolo_people):
                if any(overlap(box, other) > .30 for other in people):
                    continue
                if any(overlap(box, device) > .42 for device in phones):
                    continue
                if self.live and not self.webcam:
                    recovered = crop_pose(self.aux[1], frame, box)
                    if recovered is None:
                        continue
                    mapped, points = recovered
                    if not (body_visible(mapped, points)
                            or np.count_nonzero(points[:5, 2] >= .35) >= 2):
                        continue
                    pose_map[tuple(box)] = points
                people.append(box)
            kept = []
            merge = .32 if self.live and not self.webcam else .45
            def rank(box):
                # Retain a body with actual phone support ahead of a larger
                # overlapping detection with no corresponding wrist pair.
                k = pose_map.get(tuple(box))
                paired = k is not None and any(phone.paired_hold(k,b,self.workspaces)
                                                for b in self.paired)
                return (not paired, -box[2]*box[3])
            for box in sorted(people, key=rank):
                if all(overlap(box, other) < merge for other in kept):
                    kept.append(box)
            self.poses = {tuple(b): pose_map[tuple(b)] for b in kept if tuple(b) in pose_map}
            return kept, phones
        if self.pose_net is not None:
            if pose_inference_failed:
                bodies = []
            else:
                bodies = verified_pose_people(
                    [(b,k) for b,k in poses], phones
                )
        else:
            # Preserve the existing NanoDet fallback when pose verification is unavailable.
            bodies = [b for b,_ in poses]
            # Look for people missed by pose estimation.
            for person in people:
                # Skip bodies already represented by a pose.
                if any(overlap(person,b) > .22 for b in bodies):
                    # Avoid tracking the same person twice.
                    continue
                # Reject a body that duplicates a phone.
                if any(overlap(person,p) > .42 for p in phones):
                    # Keep the device label for this region.
                    continue
                # Retain remaining NanoDet bodies only when pose verification is unavailable.
                bodies.append(person)
        # Return the combined detections.
        return bodies, phones

    def _webcam_face_phones(self, frame, poses):
        """Magnify the face so a demo phone at the ear or in front of the camera is visible."""
        h, w = frame.shape[:2]
        found = []
        for box, points in poses:
            if points[0, 2] < .5:
                continue
            span = upper_scale(points)
            cx, cy = points[0, :2]
            radius = max(56, round(1.2*span))
            x1, y1 = max(0, int(cx-radius)), max(0, int(cy-radius))
            x2, y2 = min(w, int(cx+radius)), min(h, int(cy+1.15*radius))
            crop = frame[y1:y2, x1:x2]
            if min(crop.shape[:2]) < 40:
                continue
            for local, confidence in phone.infer(self.aux[0], phone.blob(crop)):
                mapped = [local[0]+x1, local[1]+y1, local[2], local[3]]
                if phone.face_hold(points, mapped) is not None or phone.grip(points, mapped) is not None:
                    found.append((mapped, confidence))
        return found

    def _room_face_phones(self, frame, poses, limit=3):
        """Magnify an ear when a CCTV wrist is raised to the head."""
        h, w = frame.shape[:2]
        found = []
        ranked = []
        for box, points in poses:
            ears = [points[i, :2] for i in (3, 4) if points[i, 2] >= .35]
            wrists = [points[i, :2] for i in (9, 10) if points[i, 2] >= .40]
            if not ears or not wrists:
                continue
            span = upper_scale(points)
            distance = min(float(np.linalg.norm(wrist-ear)) for wrist in wrists for ear in ears) / span
            # A raised forearm puts the wrist below the ear, so allow about one span.
            if distance <= 1.20:
                ranked.append((distance, points, span, ears))
        for _, points, span, ears in sorted(ranked, key=lambda item: item[0])[:limit]:
            cx, cy = points[0, :2] if points[0, 2] >= .35 else ears[0]
            radius = max(72, round(1.8*span))
            x1, y1 = max(0, int(cx-radius)), max(0, int(cy-radius))
            x2, y2 = min(w, int(cx+radius)), min(h, int(cy+1.3*radius))
            crop = frame[y1:y2, x1:x2]
            if min(crop.shape[:2]) < 36:
                continue
            for local, confidence in phone.infer(self.aux[0], phone.blob(crop)):
                mapped = [local[0]+x1, local[1]+y1, local[2], local[3]]
                if phone.face_hold(points, mapped) is not None or phone.grip(points, mapped) is not None:
                    found.append((mapped, confidence))
        return found

    def _paired_devices(self, frame, points):
        """Magnify the full two-hand region without splitting it across tiles."""
        x,y = points[9:11,:2].mean(axis=0)
        radius = max(48,round(1.35*upper_scale(points)))
        left,top = max(0,round(x-radius)),max(0,round(y-radius))
        crop = frame[top:round(y+radius),left:round(x+radius)]
        if min(crop.shape[:2]) < 32:
            return []
        found = []
        for (a,b,w,h),score in phone.infer(self.aux[0],phone.blob(crop)):
            box = [a+left,b+top,w,h]
            if phone.paired_hold(points,box,self.workspaces):
                found.append((box,score))
        return found

    def _person_box_phones(self, frame, people, limit=2):
        """Look for a phone inside a YOLO person box when pose wrists are missing."""
        h, w = frame.shape[:2]
        found = []
        ranked = sorted(people, key=lambda box: -(box[2] * box[3]))[:limit]
        for x, y, bw, bh in ranked:
            pad = max(12, round(.20 * max(bw, bh)))
            x1, y1 = max(0, x-pad), max(0, y-pad)
            x2, y2 = min(w, x+bw+pad), min(h, y+bh+pad)
            crop = frame[y1:y2, x1:x2]
            if min(crop.shape[:2]) < 36:
                continue
            for local, confidence in phone.infer(self.aux[0], phone.blob(crop), min_score=.14):
                found.append(([local[0]+x1, local[1]+y1, local[2], local[3]], confidence))
        return found

    # Classify events without writing files.
    def analyze(self, frame, now):
        # Prevent old alerts from producing new snapshots.
        self.events = []
        # Detect current people and devices.
        if self.live and not self.webcam:
            # Previous positions guide the crop only. Never add a vote from memory.
            self.follow_hands = phone.pending_centers(self.handling.history, now, self.handling.gap)
        people, phones = self.detect(frame)
        if self.pose_net is None:
            confirmed_people = self.fallback_people.update(people, now)
            people = [person for person in people if tuple(person) in confirmed_people]
        else:
            # Pose-verified detections use the existing immediate path.
            self.fallback_people.previous = []
        # Show accepted device boxes. Phone use is a separate repeated-grip rule.
        marks = []
        # Update track positions even when no event occurs.
        track_ids = self.person_tracker.update(people, now)
        poses = {tid:self.poses[tuple(b)] for b,tid in zip(people,track_ids)
                 if tuple(b) in self.poses}
        interaction = self.activity.interaction(poses, now)
        cropped = {tid for b,tid in zip(people,track_ids)
                   if b[1] <= .03*frame.shape[0] and b[2] > .5*frame.shape[1]}
        phone_owners = self.handling.update(poses, phones, self.workspaces, now,
                                            cropped=cropped, paired=self.paired)
        matched_tracks = set(phone_owners.values())
        for index, box in enumerate(phones):
            if self.live and not self.webcam and index not in self.handling.supported:
                continue
            marks.append((box, "phone"))
        self.last_devices = [(now,box) for box in phones]
        # Collect smoking candidates before confirmation.
        candidates = []
        repeated = set()
        # Evaluate each visible person.
        for person, tid in zip(people,track_ids):
            confirmed_motion = False
            if self.aux:
                if tid not in poses:
                    continue
                points = poses[tid]
                # A phone, bottle or cup in the hand can mimic a smoking gesture.
                if tid in matched_tracks or any(hand_distance(points,b) < .23
                                                for b in phones + self.drinks):
                    self.activity.gestures.pop(tid, None)
                    self.activity.smoke_votes.pop(tid, None)
                    continue
                state = mouth_state(points)
                if self.webcam and state is not True and hand_at_mouth(frame, points):
                    state = True
                confirmed_motion = self.activity.smoking_motion(tid, points, now, state)
                if self.webcam:
                    confirmed_motion = confirmed_motion or self.activity.smoking_hold(tid, points, now, state)
                if state is not True:
                    continue
            # Read the person rectangle.
            a, b, c, d = person
            # Skip tiny crops and disabled models.
            if "smoking" in self.models and min(c, d) >= 48:
                # Focus on the upper body.
                crop = frame[b:b+int(.65*d), a:a+c]
                if self.aux:
                    # Center on the face and hand instead of including the desk.
                    x,y = points[0,:2]
                    span = upper_scale(points)
                    if self.webcam:
                        # Close-up laptop framing needs a tight mouth crop.
                        # The shoulder span is large, so a wide crop drowns the hand.
                        crop = frame[max(0,int(y-.12*span)):min(frame.shape[0], int(y+.42*span)),
                                     max(0,int(x-.48*span)):min(frame.shape[1], int(x+.48*span))]
                    else:
                        radius = max(24, round(.68*span))
                        crop = frame[max(0,int(y-.72*radius)):int(y+1.28*radius),
                                     max(0,int(x-radius)):int(x+radius)]
                    if min(crop.shape[:2]) < 32:
                        continue
                # Apply the behavior probability threshold.
                cutoff = .75 if self.webcam else .8
                positive = score(self.models["smoking"], self.encoder(crop)) >= cutoff
                if self.aux:
                    supported = self.activity.smoke_evidence(tid, now, positive)
                    if confirmed_motion and supported:
                        repeated.add(tuple(person))
                if positive and (not self.aux or confirmed_motion):
                    # Remember positive body boxes.
                    candidates.append(person)
        # Require repeated smoking evidence.
        smoking = self.smoking.update(candidates, now) | repeated
        # Build independent alerts for each tracked person.
        for person, tid in zip(people, track_ids):
            # Start with a clean label list.
            alerts = []
            if tid in matched_tracks:
                # Mark sustained use as possible.
                alerts.append("possible phone use")
                owned = tuple(tuple(phones[j]) for j, owner in phone_owners.items() if owner == tid)
                self.events.append(Event("phone_use", "possible phone use", tid, tuple(person), owned))
            # Check smoking independently of phone activity.
            if tuple(person) in smoking:
                # Show concurrent alerts together.
                alerts.append("possible smoking")
                # Save a separate smoking event with this track.
                self.events.append(Event("smoking", "possible smoking", tid, tuple(person)))
            # Retain a neutral label for other people.
            marks.append((person, ", ".join(alerts) or "person"))
        # Sample the scene roughly four times per second.
        if "fight" in self.models and now - self.last >= .24:
            # Detect a break in the temporal window.
            if now - self.last > self.confirmation_gap:
                # Avoid spanning a long gap with unrelated frames.
                self.sequence.clear()
            # Append the latest whole-frame embedding.
            self.sequence.append(self.encoder(frame))
            # Record the actual sample time.
            self.last = now
        # Require a complete feature window before classification.
        fight = (interaction or not self.aux) and len(self.sequence) == 5 and score(self.models["fight"], temporal(self.sequence)) >= .8
        # Handle scene alerts without attributing a person.
        if fight:
            # Use one scene cooldown for fighting.
            self.events.append(Event("fighting", "possible fight"))
        # Close-range hand contact is a review cue, not a finding of misconduct.
        harassment = bool(self.aux and self.activity.harassment and not fight)
        if harassment:
            self.events.append(Event("harassment", "possible harassment"))
        # Preserve the public preview API.
        return marks, fight


# Share annotations with the local dashboard.
def draw_marks(frame, marks, writer, events, now):
    for (x,y,w,h), label in sorted(marks, key=lambda mark: mark[1] == "phone"):
        # Distinguish devices and alerts by color.
        color = (255,210,0) if label == "phone" else (
            (70,210,90) if label == "person" else (0,155,255))
        # Outline the current detection.
        cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
        # Keep labels above the frame boundary.
        cv2.putText(frame, label, (x,max(18,y-6)), 0, .55, color, 2)
    # Keep countdowns out of the stored review image.
    if writer is not None:
        # Show the time until the next eligible snapshot.
        writer.draw_timers(frame, events, now)


def main():
    # Collect runtime settings.
    parser = argparse.ArgumentParser()
    # Accept a camera number or media source.
    parser.add_argument("--source", default="0")
    # Allow processing without a preview.
    parser.add_argument("--headless", action="store_true")
    # Support bounded test runs.
    parser.add_argument("--frames", type=int, default=0)
    # Validate the minimum capture interval.
    parser.add_argument("--cooldown", type=positive_seconds, default=60,
                        help="Seconds between snapshots per event and track")
    # Offer a preview-only mode.
    parser.add_argument("--no-snapshots", action="store_true", help="Disable event images")
    # Accept the real start time for archived recordings.
    parser.add_argument("--recording-start", type=datetime.fromisoformat,
                        help="Original video start in ISO format, including UTC offset if known")
    # Parse before opening devices.
    args = parser.parse_args()
    if args.source.lower().startswith(("rtsp://", "rtsps://")):
        parser.error("For private RTSP input use .env.camera and Dashboard.cmd")
    # Distinguish local playback from live streams.
    file = Path(args.source).is_file() if "://" not in args.source else False
    # Prevent invented recording times for live input.
    if args.recording_start and not file:
        # Show the conflicting argument.
        parser.error("--recording-start requires a video file")
    # Avoid filesystem changes when saving is disabled.
    writer = None if args.no_snapshots else SnapshotWriter(cooldown=args.cooldown)
    camera_index = args.source.isdecimal()
    # Allow slower live inference to retain tracks.
    monitor = Monitor(track_max_age=4.5 if camera_index else (.6 if file else 1.2),
                      confirmation_gap=1.8 if camera_index else .6,
                      live=camera_index, webcam=camera_index)
    # Convert numeric camera identifiers to integers.
    if camera_index:
        # DirectShow avoids MSMF hangs on the built-in laptop camera.
        cap = cv2.VideoCapture(int(args.source), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    else:
        cap = cv2.VideoCapture(args.source)
    # Release the device even after errors.
    try:
        # Read the nominal video frame rate.
        fps = cap.get(cv2.CAP_PROP_FPS)
        # Guard against missing frame rate metadata.
        if not math.isfinite(fps) or fps <= 0:
            # Use a fallback playback time base.
            fps = 25
        # Start the timeline at frame zero.
        index = 0
        # Remember active labels for console deduplication.
        previous = set()
        # Keep window controls visible in the title.
        window = "Review | F fullscreen | Q quit"
        # Start in full screen.
        fullscreen = True
        # Continue until playback ends or the viewer exits.
        while True:
            # Acquire an unannotated source frame.
            ok, frame = cap.read()
            # Handle end of stream or camera failure.
            if not ok:
                # Distinguish startup failure from normal completion.
                if not index:
                    # Explain why no preview can start.
                    raise RuntimeError("Cannot read camera or video")
                # Finish after the final valid frame.
                break
            # Use elapsed time independent of clock adjustments.
            now = index/fps if file else time.monotonic()
            # Read local date before inference adds latency.
            captured = datetime.now().astimezone()
            # Separate analysis from presentation.
            marks, fight = monitor.analyze(frame, now)
            # Skip persistence in preview-only mode.
            if writer is not None:
                # Choose the correct source of calendar time.
                stamp, source = event_time(captured, now if file else None, args.recording_start)
                # Check active events every frame for repeat captures.
                for path in writer.save(frame, monitor.events, now, stamp, source):
                    # Show only successfully published files.
                    print(f"Snapshot saved: {path}", flush=True)
            # Exclude neutral object labels from console events.
            events = {s for _, s in marks if s not in ("person", "phone")}
            # Include a scene warning when active.
            if fight:
                # Merge the scene label into console output.
                events.add("possible fight")
                # Draw the fight message after saving clean stills.
                cv2.putText(frame, "Possible fight - review", (12, 32), 0, .8, (0,0,255), 2)
            # Log only newly active event labels.
            for event in events - previous:
                # Include the frame number for review.
                print(f"Frame {index}: {event}", flush=True)
            # Keep labels for the next comparison.
            previous = events
            # Advance the processed frame count.
            index += 1
            # Avoid GUI operations during headless inference.
            if not args.headless:
                # Draw phones last to keep their boxes visible.
                draw_marks(frame, marks, writer, monitor.events, now)
                if index == 1:
                    # Allow resizing without stretching.
                    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                    # Request the initial full-screen state.
                    cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                # Present the annotated frame.
                cv2.imshow(window, frame)
                # Process pending window input.
                key = cv2.waitKey(1) & 255
                # Support keyboard and window-close exits.
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    # Leave the loop before drawing another frame.
                    break
                # Toggle with either letter case.
                if key in (ord("f"), ord("F")):
                    # Remember the requested state.
                    fullscreen = not fullscreen
                    # Convert it to an OpenCV property value.
                    mode = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                    # Apply the new window mode.
                    cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, mode)
            # Stop at the requested frame limit.
            if index == args.frames:
                # Finish a bounded run.
                break
    finally:
        # Free the camera or video handle.
        cap.release()
        # Avoid GUI shutdown on headless systems.
        if not args.headless:
            # Close preview windows.
            cv2.destroyAllWindows()


# Keep imports safe for tests and training.
if __name__ == "__main__":
    # Launch only when invoked as a program.
    main()
