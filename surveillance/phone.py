"""Classify NanoDet phone proposals using MobileNetV2 crop features."""
# Use OpenCV image and video operations.
from typing import NamedTuple

import cv2
# Use vectorized image and model calculations.
import numpy as np
from .activity import upper_scale


# Gather weak phone detections for a second opinion.
def proposals(outputs, width, height, transform):
    # Reuse detection and tracking logic.
    from .monitor import decode
    # Limit each batch to five sufficiently large candidates.
    return [b for b in decode(outputs, width, height, .035, transform, phone_only=True)[0]
            if min(b[2:]) >= 8][:5]


# Embed phone patches together.
def encode(net, frame, boxes):
    # Accumulate fixed-size inputs.
    crops = []
    # Visit boxes in detector order.
    for x,y,w,h in boxes:
        # Include context around the device.
        pad = round(.15*max(w,h))
        # Clamp leading edges to prevent negative indexing.
        crop = frame[max(0,y-pad):y+h+pad, max(0,x-pad):x+w+pad]
        # Resize for MobileNetV2.
        crops.append(cv2.resize(crop, (224,224)))
    # Reverse BGR channels and scale intensities.
    batch = np.asarray(crops, dtype=np.float32)[:,:,:,::-1]/255
    # Center each color channel.
    batch -= np.array([.485,.456,.406],np.float32)
    # Match the training standard deviations.
    batch /= np.array([.229,.224,.225],np.float32)
    # Use batch, channel, height, width order.
    net.setInput(batch.transpose(0,3,1,2))
    # Preserve one feature vector per proposal.
    return net.forward().reshape(len(boxes),-1)


# Select at most one fallback phone.
def choose(model, features, boxes):
    # Handle empty proposal sets.
    if not boxes:
        # Avoid indexing an empty score array.
        return []
    # Apply the fitted linear model to the entire batch.
    scores = features @ model["weights"] + model["bias"]
    # Find the strongest candidate.
    i = int(np.argmax(scores))
    # Use the cutoff selected during validation.
    return [boxes[i]] if scores[i] >= model["threshold"] else []


def blob(frame):
    # Read source pixel dimensions.
    h, w = frame.shape[:2]
    # Preserve aspect ratio on a rectangular canvas.
    scale = min(640/w, 480/h)
    # Keep each resized axis nonempty.
    rw, rh = max(1, round(w*scale)), max(1, round(h*scale))
    # Compute centered border widths.
    x, y = (640-rw)//2, (480-rh)//2
    # Use the model's gray padding value.
    canvas = np.full((480,640,3), 114, np.uint8)
    # Place the scaled frame inside the canvas.
    canvas[y:y+rh,x:x+rw] = cv2.resize(frame, (rw,rh))
    # Return model input and inverse mapping.
    return cv2.dnn.blobFromImage(canvas, 1/255., swapRB=True), (x,y,scale,w,h)


# Decode one auxiliary inference pass.
def _boxes(rows, column, geometry, cutoff):
    """Map YOLO rows to source rectangles and drop near-empty boxes."""
    x, y, scale, w, h = geometry
    if not len(rows):
        return []
    center = (rows[:, :2] - [x, y]) / scale
    half = rows[:, 2:4] / (2 * scale)
    lo = np.clip(center - half, 0, [w, h]).astype(int)
    hi = np.clip(center + half, 0, [w, h]).astype(int)
    boxes = np.column_stack((lo, hi - lo)).tolist()
    keep = cv2.dnn.NMSBoxes(boxes, rows[:, column].tolist(), cutoff, .45)
    return [boxes[i] for i in np.asarray(keep, dtype=int).ravel() if min(boxes[i][2:]) >= 4]


def infer(net, inputs, pose=False, workspaces=None, drinks=None, people=None,
          person_cutoff=.35, min_score=None):
    # Unpack source geometry.
    tensor, (x,y,scale,w,h) = inputs
    # Reuse the preprocessed tensor.
    net.setInput(tensor)
    # Move detections into rows.
    rows = net.forward()[0].T
    # Select pose confidence or COCO phone confidence.
    column, cutoff = (4,.40) if pose else (71,.18)
    if min_score is not None:
        cutoff = min_score
    if not pose and people is not None:
        # COCO person is class 0. Keep it only when it outscores the other classes.
        person_rows = rows[(rows[:, 4] >= person_cutoff) & (rows[:, 4] >= rows[:, 5:].max(axis=1))]
        people.extend(_boxes(person_rows, 4, (x, y, scale, w, h), person_cutoff))
    if not pose:
        # Read laptop, mouse and keyboard boxes from the same COCO pass.
        if workspaces is not None:
            # COCO screen, laptop, mouse and keyboard after four box channels.
            workspace_scores = rows[:, [66, 67, 68, 70]].max(axis=1)
            screens = rows[:, 66:68].max(axis=1)
            # Keep competing screen anchors even when a crop slightly favors phone.
            screen = (screens >= .30) & (screens >= rows[:,71] * .75)
            equipment = (workspace_scores >= .35) & (workspace_scores >= rows[:,71] + .08)
            for index in np.flatnonzero(screen | equipment):
                cx, cy, bw, bh = rows[index, :4]
                mapped = ((cx-x-bw/2)/scale, (cy-y-bh/2)/scale, bw/scale, bh/scale)
                # Phone-sized keyboard or mouse hits would otherwise hide a real device.
                if min(mapped[2:]) < 8:
                    continue
                workspaces.append(mapped)
        # COCO bottle, wine glass and cup, after four geometry channels.
        if drinks is not None:
            for index in np.flatnonzero(rows[:,43:46].max(axis=1) >= .38):
                cx,cy,bw,bh = rows[index,:4]
                drinks.append(((cx-x-bw/2)/scale,(cy-y-bh/2)/scale,bw/scale,bh/scale))
        # Reject anchors that favor another object, including remotes and books.
        rows = rows[rows[:,column] >= rows[:,4:].max(axis=1)]
    # Discard weak predictions before box conversion.
    rows = rows[rows[:,column] >= cutoff]
    # Handle an empty scene.
    if not len(rows):
        # Avoid suppression on empty arrays.
        return []
    # Undo centering and scaling.
    center = (rows[:,:2] - [x,y])/scale
    # Convert full dimensions to half extents.
    half = rows[:,2:4]/(2*scale)
    # Clip top-left corners.
    lo = np.clip(center-half, 0, [w,h]).astype(int)
    # Clip bottom-right corners.
    hi = np.clip(center+half, 0, [w,h]).astype(int)
    # Convert corners to OpenCV rectangles.
    boxes = np.column_stack((lo,hi-lo)).tolist()
    # Keep stronger boxes when detections overlap.
    keep = cv2.dnn.NMSBoxes(boxes,rows[:,column].tolist(),cutoff,.45)
    # Collect source-space results.
    result = []
    # Handle flat and nested OpenCV indices.
    for i in np.asarray(keep,dtype=int).ravel():
        # Reject nearly empty clipped boxes.
        if min(boxes[i][2:]) < 4:
            # Skip unusable coordinates.
            continue
        # Pose exports include landmark triplets.
        if pose:
            # Keep coordinates and confidence for 17 landmarks.
            points = rows[i,5:].reshape(17,3).copy()
            # Restore only the coordinate channels.
            points[:,:2] = (points[:,:2]-[x,y])/scale
            # Pair landmarks with their body box.
            result.append((boxes[i],points))
        else:
            # Keep device confidence for later verification.
            result.append((boxes[i],float(rows[i,column])))
    # Return surviving predictions.
    return result

def hand_devices(net, frame, poses, *, scored=False, room_pass=None):
    """Magnify hands in a single detector pass, prioritizing raised wrists."""
    from .activity import hand_distance
    regions = []
    for box, points in poses:
        span = upper_scale(points)
        for index in (9,10):
            x,y,confidence = points[index]
            if confidence < .4:
                continue
            elbow = points[index-2]
            lifted = elbow[2]>.4 and y<elbow[1]
            # Include forearm context and the space beyond the wrist.
            side = max(52, round(min(.85*box[2],1.8*span)))
            if elbow[2]>.4:
                x,y = points[index,:2] + np.clip((points[index,:2]-elbow[:2])*.18,
                                                -.1*side, .1*side)
            regions.append((lifted,x,y,side,points))
    if room_pass is not None and regions:
        # Cycle through desk positions in groups. Preserve three passes for votes.
        regions.sort(key=lambda r: r[1])
        offset = (room_pass // 3 * 4) % len(regions)
        regions = regions[offset:] + regions[:offset]
    else:
        regions.sort(key=lambda r:r[0], reverse=True)
    tiles = []
    canvas = np.full((480,640,3),114,np.uint8)
    columns = 3 if len(regions)>4 else 2
    width = 640//columns
    size = min(width,240)
    pad = (width-size)//2
    for _,x,y,side,points in regions:
        if len(tiles) == columns*2:
            break
        if any(abs(x-l-w/2)<.3*w and abs(y-t-h/2)<.3*h for l,t,w,h,_ in tiles):
            continue
        left = max(0,min(frame.shape[1]-side, round(x-side/2)))
        top = max(0,min(frame.shape[0]-side, round(y-side/2)))
        crop = frame[top:top+side,left:left+side]
        h,w = crop.shape[:2]
        if min(h,w)<20:
            continue
        u,v = len(tiles)%columns*width+pad, len(tiles)//columns*240
        canvas[v:v+size,u:u+size] = cv2.resize(crop,(size,size))
        tiles.append((left,top,w,h,points))
    if not tiles:
        return []
    found = []
    for (x,y,w,h), confidence in infer(net,blob(canvas)):
        index = (y//240)*columns+x//width
        u,v = x%width-pad, y%240
        if index>=len(tiles) or u<0 or u+w>size or v+h>size or confidence<.20:
            continue
        left,top,cw,ch,points = tiles[index]
        box = [left+round(u*cw/size), top+round(v*ch/size),round(w*cw/size),round(h*ch/size)]
        if min(box[2:])>=4 and hand_distance(points,box)<.38:
            found.append((box, confidence) if scored else box)
    return found


def on_computer(box, workspaces):
    """Suppress small proposals inside a detected laptop, keyboard or mouse."""
    x, y, w, h = box
    area = max(1, w * h)
    for a,b,c,d in workspaces:
        if min(c,d) < 20:
            continue
        intersection = max(0,min(x+w,a+c)-max(x,a))*max(0,min(y+h,b+d)-max(y,b))
        if intersection >= .50*area or (c*d > 2.2*area and
                a <= x+w/2 <= a+c and b <= y+h/2 <= b+d):
            return True
    return False


def using_computer(points, workspaces):
    """A visible wrist at an input device or screen vetoes that track only."""
    pad = max(2., .10 * upper_scale(points))
    return any(a-pad <= x <= a+w+pad and b-pad <= y <= b+h+pad
               for x,y,confidence in points[9:11] if confidence >= .4
               for a,b,w,h in workspaces)


def angled_support(points, box):
    """Verify a raised phone using the forearms in a foreshortened side view."""
    if min(points[5:11,2]) < .50:
        return False
    x,y,w,h = box
    span = upper_scale(points)
    center = np.array([x+w/2,y+h/2])
    wrists = points[9:11,:2]
    arms = wrists-points[7:9,:2]
    # Side views compress shoulder width. Use visible forearm length as
    # a bounded second scale instead of treating the device as a screen.
    span = max(span, min(1.5*span, float(np.linalg.norm(arms,axis=1).max())))
    if not (.22*span <= max(w,h) <= .90*span and min(w,h) >= .40*max(w,h)):
        return False
    # Require both hands at the device and a forearm clearly raised from
    # the desk. Short extensions account for wrists ending before the palm.
    if (arms[:,1].min() > -.25*span or np.ptp(wrists[:,1]) < .32*span
            or center[1] > points[5:7,1].mean()+.90*span
            or not wrists[:,1].min()-.30*h <= center[1] <= wrists[:,1].max()-.16*h):
        return False
    palms = wrists + np.clip(.25*arms,-.22*span,.22*span)
    def distances(anchors):
        return np.linalg.norm(np.maximum(abs(anchors-center)-[w/2,h/2],0),axis=1)
    gaps = np.minimum(distances(wrists), distances(palms))
    return bool(gaps.max() <= .20*span and gaps.min() <= .06*span)


def paired_hold(points, box, workspaces):
    """Check a compact phone between two hands seen obliquely from above."""
    if min(points[5:7,2]) < .4 or min(points[9:11,2]) < .55:
        return False
    span = upper_scale(points)
    x,y,w,h = box
    center = np.array([x+w/2, y+h/2])
    hands = points[9:11,:2]
    standard = (.18*span <= max(w,h) <= .85*span and min(w,h) >= .36*max(w,h)
            and hands[:,0].min() < center[0] < hands[:,0].max()
            and np.ptp(hands[:,0]) >= .55*w
            and hands[:,1].max() >= center[1]+.16*h
            and center[1] <= points[5:7,1].mean()+.65*span)
    gap = np.maximum(abs(hands-center)-[w/2,h/2],0)
    if not ((standard and np.linalg.norm(gap,axis=1).max() <= .23*span)
            or angled_support(points,box)):
        return False
    # Permit a wrist projected just over a laptop edge, never a phone
    # centered on equipment or hands positioned over the keyboard.
    for a,b,c,d in workspaces:
        if a <= center[0] <= a+c and b <= center[1] <= b+d:
            return False
        inside = [min(u-a,a+c-u,v-b,b+d-v) for u,v in hands]
        if min(inside) >= 0 or max(inside) > .22*span:
            return False
    return not on_computer(box,workspaces)


def room_hold(points, box, result):
    """Require visible support above desk level in the current room frame."""
    if not result.held or result.distance > .14 or max(box[2:]) > .90*result.span:
        return False
    if min(points[5:7,2]) < .40:
        return False
    shoulder_y = points[5:7,1].mean()
    if result.center[1] > shoulder_y + .80*result.span:
        return False
    # A wrist alongside a flat phone or sliding mouse is insufficient.
    return result.hand[1] >= result.center[1] + .12*box[3] or chest_support(points, box, result)


def chest_support(points, box, result):
    """An upright phone can be gripped on its side with a raised forearm."""
    span = result.span
    elbow = points[result.side-2]
    shoulders = points[5:7,:2].mean(axis=0)
    dx, dy = result.center - shoulders
    return bool(box[3] >= 1.15*box[2] and max(box[2:]) <= .85*span
                and abs(dx) <= .75*span and -.35*span <= dy <= .60*span
                and result.distance <= .09 and elbow[2] >= .45
                and elbow[1]-result.hand[1] >= .18*span
                and result.hand[1] >= result.center[1]-.05*box[3])


def near_face(box, poses):
    x, y, w, h = box
    for _, points in poses:
        visible = points[:5][points[:5,2] >= .45,:2]
        if len(visible):
            span = np.linalg.norm(points[5,:2]-points[6,:2])
            if np.min(np.linalg.norm(visible-[x+w/2,y+h/2],axis=1)) < .45*span:
                return True
    return False


class Grip(NamedTuple):
    distance: float
    side: int
    center: np.ndarray
    hand: np.ndarray
    span: float
    held: bool


def grip(points, box, *, room=False):
    """Return a visible gripping hand and the strength of the handling cue."""
    x,y,w,h = box
    center = np.array([x+w/2, y+h/2])
    span = upper_scale(points)
    if not .09*span <= max(w,h) <= 1.35*span or max(w,h) > 3.8*min(w,h):
        return None
    wrists = []
    for i in (9,10):
        if points[i,2] < .45:
            continue
        hand = points[i,:2]
        distance = np.linalg.norm(np.maximum(abs(hand-center)-[w/2,h/2],0))/span
        # Wrist landmarks end at the palm. Allow a short extension along the forearm.
        elbow = points[i-2]
        if elbow[2] >= .45:
            tip = hand + np.clip((hand-elbow[:2])*.25, -.14*span, .14*span)
            distance = min(distance, .05 + np.linalg.norm(np.maximum(abs(tip-center)-[w/2,h/2],0))/span)
        if distance <= .24:
            wrists.append((distance,i))
    if not wrists:
        return None
    distance,i = min(wrists)
    raised = points[i-2,2] >= .4 and points[i,1] < points[i-2,1]-.10*span
    above = center[1] < points[i,1]-.07*span
    # A device lying beside a typing hand is not evidence of a grip.
    # A seated person can hold a phone upright with both elbows on the table.
    # Require contact at the lower end and substantial clearance above the wrist.
    shoulder_y = float(points[5:7,1].mean())
    chest = shoulder_y - .35*span <= center[1] <= shoulder_y + .85*span
    bottom_grip = (chest and points[i,1] < shoulder_y + .84*span
                   and distance <= .10 and h >= 1.18*w
                   and center[1] + .18*h <= points[i,1] <= y+h+.10*span)
    # A level two-handed grip can also support a landscape phone.
    straddled = min(points[9:11,0]) < center[0] < max(points[9:11,0])
    two_hands = len(wrists)==2 and above and (h>w or (chest and straddled))
    held = (raised and above) or two_hands or bottom_grip
    result = Grip(distance, i, center, points[i,:2].copy(), span, bool(held))
    if room:
        for dist, side in sorted(wrists):
            candidate = Grip(dist, side, center, points[side,:2].copy(), span, True)
            if chest_support(points, box, candidate):
                return candidate
    return result


def _mouth_point(points):
    return points[0, :2] * .75 + points[5:7, :2].mean(0) * .25


def _beside_ear(points, box):
    """A phone at the ear sits closer to an ear landmark than to the lips."""
    ears = [points[i, :2] for i in (3, 4) if points[i, 2] >= .35]
    if not ears:
        return False
    x, y, w, h = box
    center = np.array([x+w/2, y+h/2])
    span = upper_scale(points)
    mouth = _mouth_point(points)
    mouth_dist = float(np.linalg.norm(center-mouth))
    ear_dist = min(float(np.linalg.norm(center-ear)) for ear in ears)
    return ear_dist + .04*span < mouth_dist


def near_mouth(points, box):
    """True when a box sits on the lips rather than beside the ear."""
    if points.shape != (17, 3) or points[0, 2] < .45:
        return False
    x, y, w, h = box
    span = upper_scale(points)
    mouth = _mouth_point(points)
    center = (x+w/2, y+h/2)
    if not (abs(center[1]-mouth[1]) < .30*span and abs(center[0]-mouth[0]) < .42*span):
        return False
    return not _beside_ear(points, box)


def mouth_stick(points, box):
    """A thin bar across the lips is a pen or cigarette, not a phone."""
    if points.shape != (17, 3) or points[0, 2] < .45:
        return False
    x, y, w, h = box
    span = upper_scale(points)
    if h <= 0 or w < 2.15*h or h > .20*span:
        return False
    mouth = _mouth_point(points)
    center = (x+w/2, y+h/2)
    if not (abs(center[1]-mouth[1]) < .28*span and abs(center[0]-mouth[0]) < .55*span):
        return False
    return not _beside_ear(points, box)


def face_hold(points, box):
    """Treat a close-up phone at the ear or in front of the face as held."""
    if points.shape != (17, 3) or points[0, 2] < .45:
        return None
    x, y, w, h = box
    center = np.array([x+w/2, y+h/2])
    span = upper_scale(points)
    if not .08*span <= max(w, h) <= 1.45*span or max(w, h) > 4.2*min(w, h):
        return None
    anchors = [points[0, :2]]
    anchors.extend(points[i, :2] for i in (3, 4) if points[i, 2] >= .35)
    distance = min(float(np.linalg.norm(center-anchor)) for anchor in anchors) / span
    if distance > .62:
        return None
    return Grip(distance, 9 if points[9, 2] >= points[10, 2] else 10,
                center, center.copy(), span, True)


def torso_hold(points, box):
    """Overhead CCTV often hides wrists. Treat a phone inside the torso as held."""
    if points.shape != (17, 3):
        return None
    visible = points[points[:, 2] >= .35, :2]
    if len(visible) < 3:
        return None
    x, y, w, h = box
    center = np.array([x+w/2, y+h/2])
    span = upper_scale(points)
    if not .10*span <= max(w, h) <= 1.45*span or max(w, h) > 5.2*min(w, h):
        return None
    lo = visible.min(0) - [.18*span, .10*span]
    hi = visible.max(0) + [.18*span, .35*span]
    if not (lo[0] <= center[0] <= hi[0] and lo[1] <= center[1] <= hi[1]):
        return None
    if points[0, 2] >= .35 and center[1] < points[0, 1] - .08*span:
        return None
    side = 9 if points[9, 2] >= points[10, 2] else 10
    hand = points[side, :2] if points[side, 2] >= .30 else center
    return Grip(float(np.linalg.norm(center-hand))/span, side, center, hand.copy(), span, True)


def pending_centers(history, now, gap):
    """Prefer recent unconfirmed grips until the confirmation window expires."""
    centers = []
    for rows in history.values():
        fresh = [g.center for t,g,_ in rows[-5:] if g is not None and 0 <= now-t <= 2*gap]
        if fresh and len(fresh) < 3 and now-rows[0][0] <= 4*gap:
            centers.append(fresh[-1].copy())
    return centers


class Handling:
    """Confirm repeated hand and device observations for the same person."""
    def __init__(self, gap, window=4, webcam=False, room=False):
        self.window = window
        self.gap = gap
        self.webcam = webcam
        self.room = room
        self.history = {}
        self.supported = set()
        self.rejections = {}

    def update(self, poses, boxes, workspaces, now, *, cropped=(), paired=()):
        candidates = {}
        self.supported = set()
        self.rejections = dict(screen=0, no_wrist=0, ambiguous=0, computer=0, unsupported=0)
        blocked = {tid for tid, points in poses.items()
                   if self.room and using_computer(points, workspaces)}
        for index, box in enumerate(boxes):
            if on_computer(box, workspaces):
                self.rejections["screen"] += 1
                continue
            matches = []
            for tid, points in poses.items():
                result = grip(points, box, room=self.room)
                if result is None and self.webcam:
                    result = face_hold(points, box)
                if result is None and self.webcam:
                    result = torso_hold(points, box)
                if result is not None:
                    matches.append((tid, result))
            matches.sort(key=lambda match: match[1].distance)
            if not matches or (len(matches)>1 and matches[1][1].distance-matches[0][1].distance<.10):
                self.rejections["ambiguous" if matches else "no_wrist"] += 1
                continue
            tid, result = matches[0]
            # For a tightly cropped subject, allow a preview box when the
            # wrist is visibly inside the lower half. Never count it as a vote.
            points = poses[tid]
            if (self.room and tid in cropped and tid not in blocked and max(points[5:7,2]) < .4
                    and points[result.side,2] >= .8 and result.distance == 0
                    and result.hand[1] > result.center[1] + .15*box[3]
                    and max(box[2:]) <= .8*result.span):
                self.supported.add(index)
            # Resolve ownership first so a blocked user's phone cannot be
            # reassigned to a more distant colleague.
            supported_pair = (self.room and tuple(box) in paired and
                              paired_hold(points, box, workspaces))
            if supported_pair:
                result = result._replace(held=True)
            elif tid in blocked or (self.room and not room_hold(poses[tid], box, result)):
                self.rejections["computer" if tid in blocked else "unsupported"] += 1
                continue
            if tid not in candidates or result.distance < candidates[tid][1].distance:
                candidates[tid] = index, result

        for tid in blocked - candidates.keys():
            self.history.pop(tid, None)
        self.supported.update(index for index, _ in candidates.values())
        confirmed = {}
        self.history = {k:v for k,v in self.history.items() if now-v[-1][0]<=self.gap}
        for tid in poses.keys() | self.history.keys():
            history = self.history.get(tid, [])
            if tid not in candidates:
                if history and any(row[1] is not None for row in history[-(self.window-3):]):
                    history.append((now, None, False))
                else:
                    self.history.pop(tid, None)
                continue

            index, current = candidates[tid]
            moving = False
            if history:
                previous = next(g for _,g,_ in reversed(history) if g is not None)
                travel = current.center - previous.center
                # The closest wrist may alternate while typing on a held phone.
                switched = previous.side != current.side
                if (np.linalg.norm(travel)>1.25*current.span or
                        (switched and np.linalg.norm(travel)>.28*current.span)):
                    history = []
                elif not switched:
                    # Require the device itself to move together with the wrist.
                    moving = (np.linalg.norm(travel)>.13*current.span and
                              np.linalg.norm(travel-(current.hand-previous.hand))<.12*current.span)

            # Retain the start time even at high input frame rates. Test grip
            # evidence in a bounded window with at least three device sightings.
            history.append((now, current, current.held or moving))
            if len(history)>self.window+1:
                history = history[:1]+history[-self.window:]
            self.history[tid] = history
            recent = history[-self.window:]
            if (now-history[0][0]>=.4 and sum(g is not None for _,g,_ in recent)>=3
                    and sum(active for _,_,active in recent)>=2):
                confirmed[index] = tid
        return confirmed
