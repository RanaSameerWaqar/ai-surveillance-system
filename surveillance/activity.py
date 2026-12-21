"""Pose and motion checks for camera alerts. All history is session local."""
from collections import deque
from itertools import combinations
import numpy as np


def upper_scale(points):
    """Side views compress shoulder width. Use visible head height as a floor."""
    shoulders = points[5:7, :2]
    span = float(np.linalg.norm(shoulders[0]-shoulders[1]))
    if points[0,2] >= .5:
        height = float(shoulders[:,1].mean()-points[0,1])
        span = max(span, min(2.5*span, .95*height))
    return max(8., span)


def body_visible(box, points):
    if points.shape != (17, 3):
        return False
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return False

    visible = points[:, 2] >= .45
    if not visible[5:7].all() or np.count_nonzero(visible[5:]) < 4:
        return False

    shoulders = points[5:7, :2]
    if np.any(shoulders[:, 0] < x) or np.any(shoulders[:, 0] > x+w):
        return False
    if np.any(shoulders[:, 1] < y) or np.any(shoulders[:, 1] > y+h):
        return False

    span = np.linalg.norm(shoulders[0] - shoulders[1])
    if span < max(6, .11 * w):
        return False

    shoulder_y = float(shoulders[:, 1].mean())
    vertical_shoulder_gap = abs(float(shoulders[0, 1] - shoulders[1, 1]))
    if vertical_shoulder_gap > max(.12 * span, .12 * h):
        return False

    face = points[:5]
    face_visible = face[face[:, 2] >= .45, :2]
    if len(face_visible):
        face_y = float(face_visible[:, 1].min())
        if face_y >= shoulder_y - max(2, .06 * span):
            return False

    hips = points[11:13]
    hips_visible = hips[:, 2] >= .45
    if hips_visible.all():
        hip_points = hips[:, :2]
        if np.any(hip_points[:, 0] < x) or np.any(hip_points[:, 0] > x+w):
            return False
        if np.any(hip_points[:, 1] < y) or np.any(hip_points[:, 1] > y+h):
            return False
        if float(hip_points[:, 1].mean()) <= shoulder_y:
            return False
        if float(hip_points[:, 1].mean()) - shoulder_y < max(4, .08 * h):
            return False

    if len(face_visible) >= 2 and not hips_visible.all():
        arms = points[7:11]
        arm_visible = arms[:, 2] >= .45
        if np.count_nonzero(arm_visible) < 2:
            return False
        arm_points = arms[arm_visible, :2]
        if np.any(arm_points[:, 0] < x) or np.any(arm_points[:, 0] > x+w):
            return False
        if np.any(arm_points[:, 1] < y) or np.any(arm_points[:, 1] > y+h):
            return False
        if np.any(arm_points[:, 1] > shoulder_y + 2 * upper_scale(points)):
            return False
        return True

    return len(face_visible) >= 2 or hips_visible.all()


def hand_distance(points, box):
    wrists = points[9:11]
    wrists = wrists[wrists[:, 2] >= .4, :2]
    if not len(wrists):
        return float("inf")
    x, y, w, h = box
    delta = np.maximum(np.abs(wrists - [x+w/2, y+h/2]) - [w/2, h/2], 0)
    return float(np.min(np.linalg.norm(delta, axis=1))) / upper_scale(points)


def mouth_state(points):
    if points[0, 2] < .5:
        return None
    shoulder = points[5:7, :2].mean(0)
    mouth = points[0, :2] * .75 + shoulder * .25
    hands = points[9:11]
    hands = hands[hands[:, 2] >= .5, :2]
    if not len(hands):
        return None
    span = upper_scale(points)
    distance = np.min(np.linalg.norm(hands - mouth, axis=1)) / span
    # Estimate fingertips from a bent forearm when the wrist is below the lips.
    for i in (9, 10):
        wrist, elbow = points[i], points[i-2]
        if min(wrist[2], elbow[2]) >= .5 and wrist[1] < elbow[1]:
            tip = wrist[:2] + np.clip((wrist[:2]-elbow[:2])*.28, -.18*span, .18*span)
            distance = min(distance, np.linalg.norm(tip-mouth)/span)
    if distance <= .36:
        return True
    if distance >= .65:
        return False
    return None


class Activity:
    def __init__(self, gap):
        self.gap = gap
        self.previous = {}
        self.observations = deque(maxlen=256)
        self.pairs = {}
        self.gestures = {}
        self.smoke_votes = {}

    def smoke_evidence(self, tid, now, positive):
        """Two visually supported approaches can be separated by a lowered hand."""
        times = self.smoke_votes.setdefault(tid, deque(maxlen=8))
        while times and now-times[0] > 30:
            times.popleft()
        if positive:
            times.append(now)
        return positive and len(times) >= 2 and now-times[0] >= 1.5

    def smoking_motion(self, tid, points, now):
        # A resting hand cannot start an alert. Require two approaches.
        state = mouth_state(points)
        last, away, first, confirmed = self.gestures.get(tid, (now, False, None, False))
        if now-last > self.gap or (first is not None and now-first > 30):
            away, first, confirmed = False, None, False
        if state is False:
            away, confirmed = True, False
        elif state is True and away:
            if first is None:
                first = now
            elif now-first >= 1.5:
                confirmed = True
            away = False
        self.gestures[tid] = now, away, first, confirmed
        return state is True and confirmed

    def interaction(self, poses, now):
        # Fit a robust baseline of upper body displacement from live observations.
        # Only previous samples influence this frame. Bound adaptation to avoid drift.
        threshold = .20
        if len(self.observations) >= 24:
            values = np.asarray(self.observations)
            median = np.median(values)
            threshold = float(np.clip(median + 4*np.median(abs(values-median)), .16, .38))
        self.threshold = threshold
        moving = set()
        for tid, points in poses.items():
            if tid not in self.previous:
                continue
            last, old = self.previous[tid]
            if not 0 < now-last <= self.gap:
                continue
            span = max(8, np.linalg.norm(old[5,:2]-old[6,:2]))
            valid = (points[:9,2] >= .45) & (old[:9,2] >= .45)
            motion = np.linalg.norm(points[:9,:2]-old[:9,:2], axis=1)/span
            if valid.sum() >= 3:
                value = float(np.median(motion[valid]))
                self.observations.append(value)
                if value > threshold:
                    moving.add(tid)
        self.previous = {tid:(now,p) for tid,p in poses.items()}
        self.gestures = {k:v for k,v in self.gestures.items() if now-v[0] <= self.gap}
        self.smoke_votes = {k:v for k,v in self.smoke_votes.items() if k in self.gestures}
        pairs = {}
        for a,b in combinations(sorted(moving), 2):
            p,q = poses[a],poses[b]
            span = max(np.linalg.norm(k[5,:2]-k[6,:2]) for k in (p,q))
            if np.linalg.norm(p[5:7,:2].mean(0)-q[5:7,:2].mean(0)) > 2.2*span:
                continue
            # Require high contact near another upper body, not joined hands.
            if any(hand_distance(k, (*other[5:7,:2].mean(0), 0, 0)) < .65 or
                   (other[0,2] >= .45 and hand_distance(k, (*other[0,:2],0,0)) < .65)
                   for k,other in ((p,q),(q,p))):
                pairs[a,b] = self.pairs.get((a,b),0)+1
        self.pairs = pairs
        return any(count >= 2 for count in pairs.values())
