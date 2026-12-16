import argparse
from collections import deque
import math
from pathlib import Path
import time

import cv2
import numpy as np
from .paths import MODELS
from .features import Encoder, score, temporal


INPUT_SIZE = 416


def prepare_detector_input(frame):
    height, width = frame.shape[:2]
    scale = min(INPUT_SIZE / width, INPUT_SIZE / height)
    resized_width = max(1, int(width * scale))
    resized_height = max(1, int(height * scale))
    pad_x = (INPUT_SIZE - resized_width) // 2
    pad_y = (INPUT_SIZE - resized_height) // 2

    mean = np.array([103.53, 116.28, 123.675], dtype=np.float32)
    std = np.array([57.375, 57.12, 58.395], dtype=np.float32)
    resized = cv2.cvtColor(
        cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2RGB,
    ).astype(np.float32)
    letterboxed = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.float32)
    letterboxed[pad_y:pad_y+resized_height, pad_x:pad_x+resized_width] = resized
    tensor = (letterboxed - mean) / std
    return tensor, (resized_width / width, resized_height / height, pad_x, pad_y)


def decode(outputs, width, height, threshold=.35, transform=None):
    if transform is None:
        scale_x, scale_y = INPUT_SIZE / width, INPUT_SIZE / height
        pad_x, pad_y = 0, 0
    else:
        scale_x, scale_y, pad_x, pad_y = transform
    layers = {a.shape[-2:]: a.reshape(a.shape[-2:]) for a in outputs}
    found = {0: [], 67: []}
    for (count, channels), classes in layers.items():
        if channels != 80:
            continue
        side = round(count ** .5)
        stride = min((8, 16, 32, 64), key=lambda s: abs(INPUT_SIZE/s - side))
        for label, boxes in found.items():
            for i in np.flatnonzero(classes[:, label] >= threshold):
                logits = layers[count, 32][i].reshape(4, 8)
                p = np.exp(logits - logits.max(axis=1, keepdims=True))
                l, t, r, b = (p @ np.arange(8)) / p.sum(axis=1) * stride
                x = (i % side + .5) * stride - .5
                y = (i // side + .5) * stride - .5
                box = np.clip([x-l, y-t, x+r, y+b], 0, INPUT_SIZE)
                source_box = np.clip(
                    [(box[0]-pad_x)/scale_x, (box[1]-pad_y)/scale_y,
                     (box[2]-pad_x)/scale_x, (box[3]-pad_y)/scale_y],
                    [0, 0, 0, 0], [width, height, width, height])
                x1, y1, x2, y2 = source_box.astype(int)
                boxes.append(([int(x1), int(y1), int(x2-x1), int(y2-y1)], float(classes[i,label])))
    if not any(k[1] == 80 for k in layers):
        raise ValueError(f"Unexpected NanoDet outputs: {list(layers)}")
    result = []
    for boxes in found.values():
        kept = []
        if boxes:
            coords, scores = zip(*boxes)
            for i in np.asarray(cv2.dnn.NMSBoxes(coords, scores, threshold, .5)).flatten():
                kept.append(coords[i])
        result.append(kept)
    return result


def near(person, phone):
    x, y, w, h = person
    a, b, c, d = phone
    return x <= a+c/2 <= x+w and y <= b+d/2 <= y+.8*h


PHONE_MATCH_AMBIGUITY_MARGIN = .05


def _phone_candidates(people, phone):
    center_x = phone[0] + phone[2] / 2
    center_y = phone[1] + phone[3] / 2
    candidates = []
    for index, person in enumerate(people):
        if near(person, phone):
            x, y, w, h = person
            distance = (
                ((center_x - (x + w/2)) / max(1, w)) ** 2
                + ((center_y - (y + .4*h)) / max(1, h)) ** 2
            )
            candidates.append((distance, index))
    return sorted(candidates)


def match_phones(people, phones):
    matched = set()
    for phone in phones:
        candidates = _phone_candidates(people, phone)
        if candidates:
            matched.add(tuple(people[candidates[0][1]]))
    return matched


def match_phone_tracks(
    people, phones, track_ids, ambiguity_margin=PHONE_MATCH_AMBIGUITY_MARGIN
):
    if len(people) != len(track_ids):
        raise ValueError("Each current person detection must have a track ID")
    if ambiguity_margin < 0:
        raise ValueError("ambiguity_margin must be non-negative")

    owners = {}
    for phone_index, phone in enumerate(phones):
        candidates = [
            (distance, person_index)
            for distance, person_index in _phone_candidates(people, phone)
            if track_ids[person_index] is not None
        ]
        if not candidates:
            continue
        if (
            len(candidates) > 1
            and candidates[1][0] - candidates[0][0] <= ambiguity_margin
        ):
            continue
        owners[phone_index] = track_ids[candidates[0][1]]
    return owners


def overlap(a, b):
    x, y, w, h = a
    u, v, r, s = b
    area = max(0, min(x+w, u+r)-max(x,u)) * max(0, min(y+h,v+s)-max(y,v))
    return area / max(1, w*h+r*s-area)


class PersonTracker:
    def __init__(self, max_age=.6, max_center_distance=.75):
        if max_age < 0:
            raise ValueError("max_age must be non-negative")
        if max_center_distance < 0:
            raise ValueError("max_center_distance must be non-negative")
        self.max_age = max_age
        self.max_center_distance = max_center_distance
        self.tracks = {}
        self.next_id = 1

    @staticmethod
    def _center_distance(previous, current):
        x, y, w, h = previous
        a, b, c, d = current
        center_x = x + w / 2
        center_y = y + h / 2
        next_center_x = a + c / 2
        next_center_y = b + d / 2
        scale = (
            math.sqrt(max(1, w * h)) + math.sqrt(max(1, c * d))
        ) / 2
        return math.hypot(center_x - next_center_x, center_y - next_center_y) / scale

    def update(self, boxes, now):
        for track_id, (_, last_seen) in list(self.tracks.items()):
            if now - last_seen > self.max_age:
                del self.tracks[track_id]

        candidates = []
        for track_id, (previous, _) in self.tracks.items():
            for index, box in enumerate(boxes):
                movement = self._center_distance(previous, box)
                if movement <= self.max_center_distance:
                    cost = 1 - overlap(previous, box) + movement
                    candidates.append((cost, track_id, index))

        assignments = {}
        used_tracks = set()
        used_detections = set()
        for _, track_id, index in sorted(candidates):
            if track_id not in used_tracks and index not in used_detections:
                assignments[index] = track_id
                used_tracks.add(track_id)
                used_detections.add(index)

        track_ids = []
        for index, box in enumerate(boxes):
            track_id = assignments.get(index)
            if track_id is None:
                track_id = self.next_id
                self.next_id += 1
            self.tracks[track_id] = (tuple(box), now)
            track_ids.append(track_id)
        return track_ids


class Confirmation:
    def __init__(self):
        self.previous = []

    def update(self, boxes, now):
        pending = []
        confirmed = set()
        for box in boxes:
            match = max(self.previous, key=lambda p: overlap(p[0], box), default=None)
            since, hits = now, 1
            if match and overlap(match[0], box) >= .5 and now - match[1] <= .6:
                self.previous.remove(match)
                since, hits = match[2], match[3] + 1
            pending.append((box, now, since, hits))
            if hits >= 3 and now - since >= .4:
                confirmed.add(tuple(box))
        self.previous = pending
        return confirmed


class Monitor:
    def __init__(self, track_max_age=.6):
        try:
            self.detector = cv2.dnn.readNet(str(MODELS / "detector.onnx"))
        except cv2.error:
            self.detector = cv2.dnn.readNet(str(MODELS / "test.onnx"))
        self.models = {}
        for task in ("smoking", "fight"):
            if (MODELS / (task + ".npz")).exists():
                with np.load(MODELS / (task + ".npz")) as data:
                    self.models[task] = dict(data)
                print(task, "loaded", flush=True)
            else:
                print(task, "disabled, missing trained weights")
        self.encoder = Encoder() if self.models else None
        self.sequence = deque(maxlen=5)
        self.last = -1
        self.smoking = Confirmation()
        self.phone = Confirmation()
        self.person_tracker = PersonTracker(max_age=track_max_age)

    def detect(self, frame):
        h, w = frame.shape[:2]
        x, transform = prepare_detector_input(frame)
        self.detector.setInput(cv2.dnn.blobFromImage(x))
        return decode(
            self.detector.forward(self.detector.getUnconnectedOutLayersNames()),
            w, h, transform=transform)

    def analyze(self, frame, now):
        people, phones = self.detect(frame)
        marks = [(p, "phone") for p in phones]
        track_ids = self.person_tracker.update(people, now)
        phone_owners = match_phone_tracks(people, phones, track_ids)
        matched_tracks = set(phone_owners.values())
        close = [
            person for person, track_id in zip(people, track_ids)
            if track_id in matched_tracks
        ]
        sustained = self.phone.update(close, now)
        candidates = []
        for person in people:
            a, b, c, d = person
            if "smoking" in self.models and min(c, d) >= 48:
                crop = frame[b:b+int(.65*d), a:a+c]
                if score(self.models["smoking"], self.encoder(crop)) >= .8:
                    candidates.append(person)
        smoking = self.smoking.update(candidates, now)
        for person in people:
            alerts = []
            if tuple(person) in sustained:
                alerts.append("possible phone use")
            elif person in close:
                alerts.append("phone nearby")
            if tuple(person) in smoking:
                alerts.append("possible smoking")
            marks.append((person, ", ".join(alerts) or "person"))
        if "fight" in self.models and now - self.last >= .24:
            if now - self.last > .6:
                self.sequence.clear()
            self.sequence.append(self.encoder(frame))
            self.last = now
        fight = len(self.sequence) == 5 and score(self.models["fight"], temporal(self.sequence)) >= .8
        return marks, fight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=0)
    args = parser.parse_args()
    monitor = Monitor()
    file = Path(args.source).is_file() if "://" not in args.source else False
    cap = cv2.VideoCapture(int(args.source) if args.source.isdecimal() else args.source)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        index = 0
        previous = set()
        window = "Review | F fullscreen | Q quit"
        fullscreen = True
        while True:
            ok, frame = cap.read()
            if not ok:
                if not index:
                    raise RuntimeError("Cannot read camera or video")
                break
            now = index/fps if file else time.monotonic()
            marks, fight = monitor.analyze(frame, now)
            events = {s for _, s in marks if s not in ("person", "phone")}
            if fight:
                events.add("possible fight")
                cv2.putText(frame, "Possible fight - review", (12, 32), 0, .8, (0,0,255), 2)
            for event in events - previous:
                print(f"Frame {index}: {event}", flush=True)
            previous = events
            index += 1
            if not args.headless:
                for (x,y,w,h), label in marks:
                    color = (70,210,90) if label == "person" else (0,155,255)
                    cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
                    cv2.putText(frame, label, (x,max(18,y-6)), 0, .55, color, 2)
                if index == 1:
                    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                    cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 255
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key in (ord("f"), ord("F")):
                    fullscreen = not fullscreen
                    mode = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                    cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, mode)
            if index == args.frames:
                break
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
