"""Classify NanoDet phone proposals using MobileNetV2 crop features."""
# Use OpenCV image and video operations.
import cv2
# Use vectorized image and model calculations.
import numpy as np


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
def infer(net, inputs, pose=False):
    # Unpack source geometry.
    tensor, (x,y,scale,w,h) = inputs
    # Reuse the preprocessed tensor.
    net.setInput(tensor)
    # Move detections into rows.
    rows = net.forward()[0].T
    # Select pose confidence or COCO phone confidence.
    column, cutoff = (4,.40) if pose else (71,.18)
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
