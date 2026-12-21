# Parse command-line options and display usage help.
import argparse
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
from .activity import Activity, body_visible, hand_distance, mouth_state, upper_scale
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


def room_poses(net, frame, poses, index):
    """Refine distant people in one overlapping room section per live pass."""
    h, w = frame.shape[:2]
    # Webcams and close-up scenes do not benefit from splitting the view.
    if w < 1280 or (poses and all(b[2] > .30*w for b,_ in poses)):
        return poses
    # Hold the same side for a confirmation window before rotating.
    width = round(.58*w)
    left = 0 if (index//4)%2 == 0 else w-width
    top = round(.08*h)
    bottom = round(.90*h)
    tile = frame[top:bottom, left:left+width]
    result = list(poses)
    for local, points in phone.infer(net, phone.blob(tile), pose=True):
        # Discard fragments cut through by the internal tile edge.
        x,y,bw,bh = local
        if (left and x < 3) or (not left and x+bw >= width-3):
            continue
        if not body_visible(local, points):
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
    def __init__(self, track_max_age=.6, confirmation_gap=.6, live=False):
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
        if (MODELS / "phone.npz").exists():
            # Open the local archive without keeping a handle.
            with np.load(MODELS / "phone.npz") as data:
                # Retain arrays after the archive closes.
                self.phone_model = dict(data)
            # Show that phone verification is active.
            print("Phone classifier loaded", flush=True)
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
        self.handling = phone.Handling(track_max_age if live else confirmation_gap, window=5 if live else 4)
        self.last_devices = []
        self.workspaces = []
        self.drinks = []
        self.scan_index = 0
        self.candidate_count = 0
        self.analysis_index = 0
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

    # Run object detection without saving any images.
    def detect(self, frame):
        # Keep the original frame dimensions.
        h, w = frame.shape[:2]
        self.workspaces = []
        self.drinks = []
        poses, devices, zoom = [], [], []
        pose_inference_failed = False
        if self.aux:
            inputs = phone.blob(frame)
            devices = phone.infer(self.aux[0], inputs, workspaces=self.workspaces, drinks=self.drinks)
            poses = [(b,k) for b,k in phone.infer(self.aux[1], inputs, pose=True)
                     if body_visible(b,k)]
            if self.live:
                poses = room_poses(self.aux[1], frame, poses, self.analysis_index)
            # Search other people's hands even if a phone is already visible on a desk.
            search = [(b,k) for b,k in poses if not any(
                confidence >= .55 and hand_distance(k,box) < .24
                for box,confidence in devices)]
            if search:
                offset = (self.scan_index//4) % len(search)
                zoom = phone.hand_devices(self.aux[0], frame, search[offset:]+search[:offset],
                                          scored=True)
                self.scan_index += 1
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
            # An independently detected device with a gripping hand can pass
            # near the face even when the crop classifier sees mostly skin.
            grips = [phone.grip(k,box) for _,k in poses]
            held = any(g is not None and g.held for g in grips)
            if phone.near_face(box,poses) and not (held and (both or confidence >= .5)):
                # Verify close face and hand crops independently, even at high confidence.
                uncertain.append(box)
            elif (confidence >= .55 or both or any(overlap(box,b)>.35 for b in nano)
                  or (confidence >= .35 and any(g is not None for g in grips))):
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
            if all(overlap(box,other)<.3 for other in phones):
                phones.append(box)
        if any(b in nano or b in weak for b in phones):
            self.nano_until = self.analysis_index+3
        self.poses = {tuple(b): k for b,k in poses}
        if self.aux:
            # Ignore unsupported object boxes such as a chair or face fragment.
            return [b for b,_ in poses], phones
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

    # Classify events without writing files.
    def analyze(self, frame, now):
        # Prevent old alerts from producing new snapshots.
        self.events = []
        # Detect current people and devices.
        people, phones = self.detect(frame)
        if self.pose_net is None:
            confirmed_people = self.fallback_people.update(people, now)
            people = [person for person in people if tuple(person) in confirmed_people]
        else:
            # Pose-verified detections use the existing immediate path.
            self.fallback_people.previous = []
        # Keep a transient proposal available to handling logic without
        # flashing a label on a person or desk in the live preview.
        marks = []
        # Update track positions even when no event occurs.
        track_ids = self.person_tracker.update(people, now)
        poses = {tid:self.poses[tuple(b)] for b,tid in zip(people,track_ids)
                 if tuple(b) in self.poses}
        interaction = self.activity.interaction(poses, now)
        phone_owners = self.handling.update(poses, phones, self.workspaces, now)
        matched_tracks = set(phone_owners.values())
        for j, box in enumerate(phones):
            if (not self.live or j in phone_owners or
                    any(now-t <= 2 and overlap(box,b)>.25 for t,b in self.last_devices)):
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
                confirmed_motion = self.activity.smoking_motion(tid, points, now)
                if mouth_state(points) is not True:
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
                    radius = max(24, round(.68*upper_scale(points)))
                    crop = frame[max(0,int(y-.72*radius)):int(y+1.28*radius),
                                 max(0,int(x-radius)):int(x+radius)]
                    if min(crop.shape[:2]) < 32:
                        continue
                # Apply the behavior probability threshold.
                positive = score(self.models["smoking"], self.encoder(crop)) >= .8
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
    # Allow slower live inference to retain tracks.
    monitor = Monitor(track_max_age=.6 if file else 1.2)
    # Convert numeric camera identifiers to integers.
    cap = cv2.VideoCapture(int(args.source) if args.source.isdecimal() else args.source)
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
