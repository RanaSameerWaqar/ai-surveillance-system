"""Evaluate saved classifiers and NanoDet boxes without fitting any models."""
import argparse
import json
import zipfile
from pathlib import Path

import cv2
from surveillance.features import score
from surveillance.monitor import Monitor, overlap
from surveillance.paths import ARCHIVES, DATA, REPORTS, ROOT
from surveillance.train import sample


def metrics(tp, fp, fn, tn=None):
    def ratio(a, b):
        return a / b if b else None
    result = dict(tp=tp, fp=fp, fn=fn, precision=ratio(tp, tp+fp),
                  recall=ratio(tp, tp+fn), f1=ratio(2*tp, 2*tp+fp+fn))
    if tn is not None:
        result.update(tn=tn, accuracy=ratio(tp+tn, tp+tn+fp+fn))
    return result


def classify(app, task, threshold, override):
    model = app.models[task]
    name = Path(str(model["archive"])).name
    archive = override or ARCHIVES / name
    if not override and not archive.exists():
        archive = ROOT / name
    labels = model["truth"].tolist()
    names = model["holdout"].tolist()
    if not names or len(names) != len(labels) or len(names) != int(model["test_count"]):
        raise ValueError("Missing or inconsistent held-out labels")
    counts = [0]*4
    with zipfile.ZipFile(archive) as z:
        for file, label in zip(names, labels):
            x = sample(z, file, app.encoder, task)
            if x is None:
                raise ValueError(f"Could not decode {file}")
            prediction = score(model, x) >= threshold
            counts[2*label + prediction] += 1
    tn, fp, fn, tp = counts
    return dict(samples=len(names), threshold=threshold, **metrics(tp, fp, fn, tn))


def matches(boxes, truth):
    remaining = list(truth)
    hits = 0
    for box in boxes:
        best = max(remaining, key=lambda b: overlap(box, b), default=None)
        if best is not None and overlap(box, best) >= .5:
            remaining.remove(best)
            hits += 1
    return hits, len(boxes)-hits, len(remaining)


def detect(app, manifest):
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not rows:
        raise ValueError("No annotated images")
    totals = {"person": [0]*3, "phone": [0]*3}
    for row in rows:
        path = manifest.parent / row["image"]
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
        for key, boxes in zip(totals, app.detect(image)):
            counts = matches(boxes, row[key])
            totals[key] = [a+b for a,b in zip(totals[key], counts)]
    return {k: dict(images=len(rows), iou=.5, confidence=.35, **metrics(*v))
            for k,v in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=.8)
    parser.add_argument("--annotations", type=Path, default=DATA/"evaluation"/"boxes.json")
    for task in ("smoking", "fight"):
        parser.add_argument("--" + task + "-archive", type=Path)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("Threshold must be between 0 and 1")
    app = Monitor()
    report = {}
    for task in ("smoking", "fight", "detector"):
        try:
            if task == "detector":
                report.update(detect(app, args.annotations))
            else:
                report[task] = classify(app, task, args.threshold, getattr(args, task+"_archive"))
        except (OSError, KeyError, ValueError, zipfile.BadZipFile, cv2.error) as exc:
            report[task] = {"error": str(exc)}
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / "accuracy.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Model        Accuracy   Precision   Recall      F1")
    for name, row in report.items():
        if "error" in row:
            print(name, "unavailable", row["error"])
            continue
        print(f"{name:12}", *(f"{row[k]:9.1%}" if row.get(k) is not None else "      N/A"
                               for k in ("accuracy", "precision", "recall", "f1")))
    print("Object boxes use precision, recall and F1 at IoU >= 0.50.")
    print("Phone use is a proximity rule and has no separate activity labels.")
    print("Report saved to", path)
    return int(any("error" in row for row in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
