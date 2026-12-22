"""Evaluate saved classifiers and NanoDet boxes without fitting any models."""
# Parse command-line options and display usage help.
import argparse
# Exchange structured records as JSON.
import json
# Read or write compressed dataset archives.
import zipfile
# Build portable filesystem paths.
from pathlib import Path

# Use OpenCV image and video operations.
import cv2
# Use the same feature scoring as live inference.
from surveillance.features import score
# Use the deployed monitor interface.
from surveillance.monitor import Monitor, overlap
# Resolve assets from the project root.
from surveillance.paths import ARCHIVES, DATA, REPORTS, ROOT
# Reuse the training data pipeline.
from surveillance.train import sample


# Summarize classification or object detection counts.
def metrics(tp, fp, fn, tn=None):
    # Handle metrics with empty denominators.
    def ratio(a, b):
        # Represent undefined scores as JSON null.
        return a / b if b else None
    # Calculate precision, recall and harmonic mean.
    result = dict(tp=tp, fp=fp, fn=fn, precision=ratio(tp, tp+fp),
                  recall=ratio(tp, tp+fn), f1=ratio(2*tp, 2*tp+fp+fn))
    # Only classifiers have a true negative count.
    if tn is not None:
        # Include accuracy when the total population is known.
        result.update(tn=tn, accuracy=ratio(tp+tn, tp+tn+fp+fn))
    # Return raw counts alongside scores.
    return result


# Evaluate the stored holdout for one behavior.
def classify(app, task, threshold, override):
    # Select task-specific parameters.
    model = app.models[task]
    # Use only the saved archive basename.
    name = Path(str(model["archive"])).name
    # Honor an explicit archive override.
    archive = override or ARCHIVES / name
    # Support earlier root-level downloads.
    if not override and not archive.exists():
        # Try the legacy location.
        archive = ROOT / name
    # Read the expected binary targets.
    labels = model["truth"].tolist()
    # Load the exact held-out archive members.
    names = model["holdout"].tolist()
    # Check label and filename alignment.
    if not names or len(names) != len(labels) or len(names) != int(model["test_count"]):
        # Stop before producing unreliable metrics.
        raise ValueError("Missing or inconsistent held-out labels")
    # Reserve TN, FP, FN and TP counters.
    counts = [0]*4
    # Open the evaluation archive once.
    with zipfile.ZipFile(archive) as z:
        # Keep every label paired with its original sample.
        for file, label in zip(names, labels):
            # Reuse the training feature pipeline.
            x = sample(z, file, app.encoder, task)
            # Reject unreadable test inputs.
            if x is None:
                # Identify the failing archive member.
                raise ValueError(f"Could not decode {file}")
            # Apply the requested classification cutoff.
            prediction = score(model, x) >= threshold
            # Encode truth and prediction as a two-bit index.
            counts[2*label + prediction] += 1
    # Unpack counts in confusion matrix order.
    tn, fp, fn, tp = counts
    # Include test size and operating threshold.
    return dict(samples=len(names), threshold=threshold, **metrics(tp, fp, fn, tn))


# Match predicted rectangles one to one.
def matches(boxes, truth):
    # Copy labels before removing matches.
    remaining = list(truth)
    # Count successful associations.
    hits = 0
    # Visit predictions in detector order.
    for box in boxes:
        # Find the closest remaining annotation by overlap.
        best = max(remaining, key=lambda b: overlap(box, b), default=None)
        # Require an intersection over union of at least half.
        if best is not None and overlap(box, best) >= .5:
            # Consume each annotation once.
            remaining.remove(best)
            # Count this true positive.
            hits += 1
    # Return hits, false positives and missed objects.
    return hits, len(boxes)-hits, len(remaining)


# Evaluate person and phone boxes independently.
def detect(app, manifest):
    # Read JSON with optional Windows byte order mark.
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    # Require at least one annotated image.
    if not rows:
        # Avoid an empty evaluation report.
        raise ValueError("No annotated images")
    # Keep separate counters for both object types.
    totals = {"person": [0]*3, "phone": [0]*3}
    # Read each labeled scene.
    for row in rows:
        # Resolve filenames beside the annotation file.
        path = manifest.parent / row["image"]
        # Load the original pixels.
        image = cv2.imread(str(path))
        # Check for a missing or corrupt photo.
        if image is None:
            # Show the exact input path.
            raise ValueError(f"Cannot read {path}")
        # Pair object labels with the detector's output order.
        for key, boxes in zip(totals, app.detect(image)):
            # Calculate one image's matching counts.
            counts = matches(boxes, row[key])
            # Accumulate counts across the dataset.
            totals[key] = [a+b for a,b in zip(totals[key], counts)]
    # Summarize each class at the matching threshold.
    return {k: dict(images=len(rows), iou=.5, confidence=.35, **metrics(*v))
            for k,v in totals.items()}


# Coordinate the local evaluation run.
def main():
    # Use the module description for command help.
    parser = argparse.ArgumentParser(description=__doc__)
    # Allow a classifier-only threshold override.
    parser.add_argument("--threshold", type=float, default=.8)
    # Locate the default box annotations.
    parser.add_argument("--annotations", type=Path, default=DATA/"evaluation"/"boxes.json")
    # Support independent classifier archives.
    for task in ("smoking", "fight"):
        # Accept a custom path for this task.
        parser.add_argument("--" + task + "-archive", type=Path)
    # Parse the requested configuration.
    args = parser.parse_args()
    # Validate probability bounds.
    if not 0 <= args.threshold <= 1:
        # Explain the supported threshold range.
        parser.error("Threshold must be between 0 and 1")
    # Load the same inference pipeline as the preview.
    app = Monitor()
    # Collect results before writing the report.
    report = {}
    # Evaluate each component independently.
    for task in ("smoking", "fight", "detector"):
        # Allow valid tasks to finish after a data error.
        try:
            # Use box overlap for object detection.
            if task == "detector":
                # Include separate person and phone entries.
                report.update(detect(app, args.annotations))
            else:
                # Use saved holdouts for behavior models.
                report[task] = classify(app, task, args.threshold, getattr(args, task+"_archive"))
        except (OSError, KeyError, ValueError, zipfile.BadZipFile, cv2.error) as exc:
            # Keep the error visible in the saved report.
            report[task] = {"error": str(exc)}
    # Ensure the report folder exists.
    REPORTS.mkdir(exist_ok=True)
    # Select the latest-run report file.
    path = REPORTS / "accuracy.json"
    # Write readable JSON for later comparison.
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Print the console column headings.
    print("Model        Accuracy   Precision   Recall      F1")
    # Show each model on its own line.
    for name, row in report.items():
        # Distinguish missing evaluations from poor scores.
        if "error" in row:
            # Display the reason a result is unavailable.
            print(name, "unavailable", row["error"])
            # Skip formatting a failed metric row.
            continue
        # Format available scores as percentages.
        print(f"{name:12}", *(f"{row[k]:9.1%}" if row.get(k) is not None else "      N/A"
                               for k in ("accuracy", "precision", "recall", "f1")))
    # Explain the box matching criterion.
    print("Object boxes use precision, recall and F1 at IoU >= 0.50.")
    # Clarify the limits of proximity labels.
    print("Phone use is a proximity rule and has no separate activity labels.")
    # Show where detailed counts were saved.
    print("Report saved to", path)
    # Signal incomplete evaluation to automated callers.
    return int(any("error" in row for row in report.values()))


# Keep helpers importable by tests.
if __name__ == "__main__":
    # Return the evaluation status to the shell.
    raise SystemExit(main())
