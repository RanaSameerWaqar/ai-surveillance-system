"""Auxiliary COCO object and pose detections for phone-to-ear events."""
# Use scalar geometry and numeric checks.
import math
# Use OpenCV image and video operations.
import cv2
# Use vectorized image and model calculations.
import numpy as np


# Prepare shared object and pose model input.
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
def infer(net, inputs, pose=False):
    # Unpack source geometry.
    tensor, (x,y,scale,w,h) = inputs
    # Reuse the preprocessed tensor.
    net.setInput(tensor)
    # Move detections into rows.
    rows = net.forward()[0].T
    # Select pose confidence or COCO phone confidence.
    column, cutoff = (4,.40) if pose else (71,.08)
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


# Test phone geometry against head landmarks.
def hand_at_ear(points, phone):
    # COCO keypoints 3/4 are ears, 5/6 shoulders and 9/10 wrists.
    x,y,w,h = phone
    # Measure proximity from the device midpoint.
    center = (x+w/2,y+h/2)
    # Use the nose as a facial reference.
    nose = points[0]
    # Require a usable reference.
    if nose[2] < .35:
        # Avoid guessing an invisible head.
        return False
    # Estimate head size from available body landmarks.
    spans = [math.dist(points[a,:2],points[b,:2])*factor
             for a,b,factor in [(5,6,.46),(1,2,2.6),(3,4,1.)]
             if min(points[a,2],points[b,2]) >= .35]
    # Check the profile view too.
    for ear in points[3:5]:
        # Ignore uncertain ear locations.
        if ear[2] >= .6:
            # Scale the visible nose-to-ear span.
            spans.append(math.dist(ear[:2], nose[:2])*1.35)
    # Require at least one scale estimate.
    if not spans:
        # Reject uncalibrated geometry.
        return False
    # Apply a lower bound for small heads.
    head = max(12.,max(spans))
    # Exclude objects much larger than the head.
    if max(w,h) > head*1.7:
        # Reject oversized devices.
        return False
    # Check both sides separately.
    for side in (0,1):
        # Pair corresponding landmarks.
        wrist, ear = points[9+side], points[3+side]
        # Close webcam shots can cut off the wrist completely.
        if (ear[2] >= .65 and x <= ear[0] <= x+w and y <= ear[1] <= y+h
                and math.dist(center,ear[:2]) < .65*head and w*h > .06*head**2):
            # Accept a visible ear behind the device.
            return True
        # Require wrist support in less clear cases.
        if wrist[2] < .25:
            # Try the opposite side.
            continue
        # The device often obscures the ear. Estimate it from the visible nose.
        target = ear[:2] if ear[2] >= .25 else nose[:2]+np.array([(.5-side)*head,0])
        # Require the hand and device to cluster around the ear.
        if (math.dist(center,target) <= .67*head and
                math.dist(wrist[:2],center) <= 1.15*head and
                math.dist(wrist[:2],target) <= 1.3*head):
            # Accept a supported phone pose.
            return True
    # No side met the geometric conditions.
    return False


# Look for a raised hand independently of device evidence.
def by_head(points):
    """Return a side only when a raised wrist is next to a visible ear."""
    # Consider either arm.
    for side in (0, 1):
        # Read three landmarks on the same side.
        ear, wrist, elbow = points[3+side], points[9+side], points[7+side]
        # Reject low-confidence joints.
        if min(ear[2], wrist[2], elbow[2], points[0,2]) < .35:
            # Check the other arm.
            continue
        # Normalize distance by visible face size.
        scale = max(10, math.dist(ear[:2], points[0,:2])*2)
        # Require an elevated wrist close to the ear.
        if wrist[1] < elbow[1] and math.dist(ear[:2], wrist[:2]) < scale*1.35:
            # Return the matching side index.
            return side
    # No reliable raised-hand cue.
    return None


# Keep recent gestures isolated by person.
class CallHistory:
    # Create a fresh session history.
    def __init__(self):
        # Map each temporary track to its recent timings.
        self.tracks = {}

    # Combine device evidence with wrist movement.
    def update(self, now, observations):
        # Remove stale gesture state.
        self.tracks = {k:v for k,v in self.tracks.items() if now-v[0] <= 1.2}
        # Collect current display labels.
        labels = {}
        # Handle each track independently.
        for track, (phone, at_ear, raised_hand) in observations.items():
            # Use old sentinel times for unseen evidence.
            last, low, start, seen, hits = self.tracks.get(track, (now, -100, now, -100, 0))
            # Observe the lower starting position.
            if phone and not at_ear and not raised_hand:
                # Remember when the phone was below the face.
                low = now
            # Record direct ear evidence.
            if at_ear:
                # Start the brief occlusion allowance.
                seen = now
            # A recently seen device can disappear behind the head.
            if at_ear or (raised_hand and (now-seen <= .8 or now-low <= 1.8)):
                # Restart interrupted streaks.
                if hits == 0 or now-last > 1.2:
                    # Establish the first observation time.
                    start, hits = now, 0
                # Count supporting frames.
                hits += 1
                # Require two observations separated in time.
                if hits >= 2 and now-start >= .18:
                    # Differentiate a recent raise from a stationary phone.
                    labels[track] = ("possible phone raised to ear" if 0 <= start-low <= 1.8
                                     else "possible phone at ear")
            else:
                # Drop the streak when supporting evidence disappears.
                hits = 0
                # Keep a weaker hand cue separate.
                if raised_hand:
                    # Avoid implying device use from pose alone.
                    labels[track] = "hand near ear"
            # Persist only the latest temporal state.
            self.tracks[track] = now, low, start, seen, hits
        # Return labels keyed by track.
        return labels
