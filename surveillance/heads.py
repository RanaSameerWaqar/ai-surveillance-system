"""Detect partially visible occupants without inferring behavior from heads."""
import cv2
import numpy as np

from .inference import camera_networks
from .paths import MODELS


MODEL = MODELS / "head.onnx"


def glass_reflection(frame, box):
    """Reject faint head silhouettes on the fixed SAP Room glass panel."""
    x, y, w, h = box
    height, width = frame.shape[:2]
    cx, cy = (x + w/2)/width, (y + h/2)/height
    if not (.46 <= cx <= .535 and .025 <= cy <= .135):
        return False
    # Keep distinct foreground heads even when they cross the panel.
    patch = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
    dark, light = np.percentile(patch, (5, 95))
    return light - dark < 65 and light < 125


def contains_head(person, head):
    x, y, w, h = person
    a, b, c, d = head
    return x <= a+c/2 <= x+w and y-.08*h <= b+d/2 <= y+.45*h


def extra_heads(people, heads):
    """Match at most one head per body, including people in overlapping rows."""
    remaining = list(heads)
    for x,y,w,h in people:
        matches = [b for b in remaining if contains_head((x,y,w,h), b)]
        if matches:
            closest = min(matches, key=lambda b:abs(b[0]+b[2]/2-x-w/2)+abs(b[1]-y))
            remaining.remove(closest)
    return remaining


class HeadDetector:
    def __init__(self):
        self.net, = camera_networks([MODEL], threads=1)
        self.previous = {}

    def scan(self, frame, side):
        # Overlapping square views preserve small heads in a wide office.
        height, width = frame.shape[:2]
        size = min(width, max(height, round(width*.55)))
        left = 0 if side==0 else width-size
        region = frame[:,left:left+size]
        scale = 640/max(height,size)
        rw, rh = round(size*scale),round(height*scale)
        ox, oy = (640-rw)//2, (640-rh)//2
        canvas = np.full((640,640,3),114,np.uint8)
        canvas[oy:oy+rh,ox:ox+rw] = cv2.resize(region,(rw,rh))
        self.net.setInput(cv2.dnn.blobFromImage(canvas,1/255.,swapRB=True))
        output = self.net.forward()[0].T
        boxes, scores = [], []
        for x,y,w,h,score in output[output[:,4] >= .42]:
            if min(w,h)<9 or not .50 <= w/h <= 1.6:
                continue
            x1 = max(0,round((x-w/2-ox)/scale))
            y1 = max(0,round((y-h/2-oy)/scale))
            x2 = min(size,round((x+w/2-ox)/scale))
            y2 = min(height,round((y+h/2-oy)/scale))
            if x2<=x1 or y2<=y1:
                continue
            box = (left+x1,y1,x2-x1,y2-y1)
            if glass_reflection(frame, box):
                continue
            boxes.append(box)
            scores.append(float(score))
        keep = cv2.dnn.NMSBoxes(boxes,scores,.42,.4)
        current = [boxes[i] for i in np.asarray(keep,dtype=int).ravel()]
        previous = self.previous.get(side,[])
        self.previous[side] = current
        # Moderately confident partial views require repeat detections.
        return [boxes[i] for i in np.asarray(keep,dtype=int).ravel()
                if scores[i]>=.7 or any(same_head(boxes[i],b) for b in previous)]


def same_head(first, second):
    a,b,c,d = first
    x,y,w,h = second
    return (abs(a+c/2-x-w/2)<.45*max(c,w)
            and abs(b+d/2-y-h/2)<.45*max(d,h))
