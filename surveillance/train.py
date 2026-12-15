import argparse
import random
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .paths import ARCHIVES, MODELS
from .features import Encoder, temporal


def sample(archive, name, encoder, task):
    data = archive.read(name)
    if task == "smoking":
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return encoder(frame) if frame is not None else None
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ("clip" + Path(name).suffix)
        path.write_bytes(data)
        cap = cv2.VideoCapture(str(path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            start = max(0, int((cap.get(cv2.CAP_PROP_FRAME_COUNT) - fps) / 2))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            seq = []
            for i in range(round(fps) + 1):
                if not cap.grab():
                    break
                if i == round(len(seq) * fps / 4):
                    ok, frame = cap.retrieve()
                    if ok:
                        seq.append(encoder(frame))
            return temporal(seq) if len(seq) == 5 else None
        finally:
            cap.release()


def fit(x, y, task, names, archive_path):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y)
    test = np.zeros(len(y), dtype=bool)
    for value in (0, 1):
        indices = np.flatnonzero(y == value)
        test[indices[:max(1, round(len(indices)*.2))]] = True
    a, c = x[~test], y[~test]
    mean, std = a.mean(0), a.std(0).clip(.001)
    a = (a - mean) / std
    # L2 regularized logistic regression, balanced by class.
    weight = len(c) / (2 * np.bincount(c)[c])
    w = np.zeros(a.shape[1])
    bias = 0.
    for epoch in range(300):
        prob = 1 / (1 + np.exp(-np.clip(a @ w + bias, -60, 60)))
        diff = (prob - c) * weight
        step = .015 / (1 + epoch / 100)
        w -= step * (a.T @ diff / len(c) + .25 * w)
        bias -= step * diff.mean()
    w /= std
    bias -= mean @ w
    logits = x[test] @ w + bias
    d = y[test]
    for threshold in (.5, .8):
        predicted = logits >= np.log(threshold / (1-threshold))
        print("threshold", threshold, "rows actual, columns predicted",
              np.bincount(2*d + predicted, minlength=4).reshape(2, 2))
    print("trained", len(c), "held out", len(d))
    MODELS.mkdir(exist_ok=True)
    temp = MODELS / (task + ".tmp.npz")
    np.savez(temp, weights=w, bias=bias, train_count=len(c), test_count=len(d),
             holdout=np.asarray(names)[test], truth=d, archive=Path(archive_path).name)
    temp.replace(MODELS / (task + ".npz"))


def train(task, limit, archive_path=None):
    encoder = Encoder()
    labels = ({"notsmoking": 0, "nonsmoking": 0, "smoking": 1} if task == "smoking"
              else {"nonviolence": 0, "violence": 1})
    rng = random.Random(42)
    x, y = [], []
    archive_path = archive_path or ARCHIVES / (task + ".zip")
    files = []
    with zipfile.ZipFile(archive_path) as archive:
        groups = [[], []]
        seen = set()
        for name in archive.namelist():
            if not name.lower().endswith((".jpg", ".jpeg", ".png", ".mp4", ".avi")):
                continue
            folder = "".join(c for c in Path(name).parent.name.lower() if c.isalpha())
            crc = archive.getinfo(name).CRC
            if folder in labels and crc not in seen:
                seen.add(crc)
                groups[labels[folder]].append(name)
        for label, names in enumerate(groups):
            rng.shuffle(names)
            print(task, label, len(names), "available", flush=True)
            for name in names[:limit]:
                row = sample(archive, name, encoder, task)
                if row is not None:
                    files.append(name)
                    x.append(row)
                    y.append(label)
                if len(y) % 100 == 0:
                    print(len(y), "processed", flush=True)
    if min(y.count(0), y.count(1)) < 5:
        raise ValueError("Insufficient samples. Check class folders and video codecs.")
    fit(x, y, task, files, archive_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["smoking", "fight"])
    parser.add_argument("--limit", type=int, help="maximum samples per class")
    parser.add_argument("--archive")
    args = parser.parse_args()
    train(args.task, args.limit, args.archive)
