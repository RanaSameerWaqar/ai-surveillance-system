"""Train a phone scoring head and compare with the original NanoDet cutoff."""
# Parse command-line options and display usage help.
import argparse
# Read the phone annotation table.
import csv
# Expose archive content as a text stream.
import io
# Exchange structured records as JSON.
import json
# Keep shuffled training splits reproducible.
import random
# Read or write compressed dataset archives.
import zipfile
# Build portable filesystem paths.
from pathlib import Path

# Use OpenCV image and video operations.
import cv2
# Use vectorized image and model calculations.
import numpy as np
# Reuse detection and tracking logic.
from .monitor import prepare_detector_input, decode, overlap
# Share standard project directories.
from .paths import MODELS, ARCHIVES, REPORTS
# Verify candidate device patches.
from .phone import proposals, encode, choose


# Stream labeled images with reproducible partitions.
def images():
    # Keep sample assignments stable.
    rng = random.Random(42)
    # Open the balanced IITR sample.
    with zipfile.ZipFile(ARCHIVES / "phone-sample.zip") as z:
        # Index device labels by filename.
        labels = {}
        # Read the archived annotation table.
        for row in csv.DictReader(io.StringIO(z.read("labels.csv").decode("utf-8-sig"))):
            # Parse corner coordinates as pixels.
            x, y, xmax, ymax = [int(row[k]) for k in ("xmin","ymin","xmax","ymax")]
            # Convert corners to width and height.
            labels.setdefault(row["filename"], []).append([x,y,xmax-x,ymax-y])
        # Process phone-present and phone-absent images separately.
        for group in ("positive", "negative"):
            # Keep the archive order for later test batches.
            all_files = [n for n in z.namelist() if n.startswith(group+"/")]
            # Stabilize the initial development subset.
            files = sorted(all_files[:60])
            # Shuffle within the original batch.
            rng.shuffle(files)
            # Require enough images for each split.
            if len(all_files) < 75:
                # Show the command to retrieve the minimum dataset.
                raise ValueError("Run python -m tools.subset phone 75 first")
            # Preserve newly added examples for evaluation.
            for i, name in enumerate(files + all_files[60:]):
                # Keep validation and both evaluation groups separate.
                split = "fresh" if i >= 75 else "test" if i >= 60 else "val" if i < 12 else "train"
                # Negative images have no device boxes.
                truth = labels[Path(name).name] if group == "positive" else []
                # Keep original pixel orientation aligned with annotations.
                frame = cv2.imdecode(np.frombuffer(z.read(name), np.uint8),
                                     cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                # Pass one decoded example at a time.
                yield split, name, frame, truth


# Collect training vectors and independent benchmark inputs.
def extract(test_only):
    # Use the same base detector as the monitor.
    net = cv2.dnn.readNet(str(MODELS / "detector.onnx"))
    # Load the pretrained patch encoder.
    encoder = cv2.dnn.readNet(str(MODELS / "features.onnx"))
    # Separate training features from evaluation records.
    rows, targets, val, test, fresh = [], [], [], [], []
    # Process one labeled image per iteration.
    for split, name, frame, truth in images():
        # Evaluation mode needs no training crops.
        if test_only and split not in ("test", "fresh"):
            # Skip fitting and tuning samples.
            continue
        # Keep source dimensions for box recovery.
        h,w = frame.shape[:2]
        # Apply the original NanoDet preprocessing.
        tensor, transform = prepare_detector_input(frame)
        # Send normalized pixels to the network.
        net.setInput(cv2.dnn.blobFromImage(tensor))
        # Collect every output scale.
        out = net.forward(net.getUnconnectedOutLayersNames())
        # Retain the original predictions for comparison.
        baseline = decode(out,w,h,transform=transform)[1]
        # Generate weaker device proposals.
        boxes = proposals(out,w,h,transform)
        # Add labeled crops only to training data.
        if split == "train":
            # Guarantee examples of actual annotated devices.
            boxes += truth
        # Embed proposals together where available.
        features = encode(encoder,frame,boxes) if boxes else []
        # Keep independent evaluation inputs.
        if split != "train":
            # Retain boxes and features without modifying them.
            {"test": test, "val": val, "fresh": fresh}[split].append(
                (name, baseline, boxes, features, truth))
            # Avoid training on evaluation labels.
            continue
        # Match each patch with its feature vector.
        for box,vec in zip(boxes,features):
            # Find the best annotation overlap.
            match = max((overlap(box, label) for label in truth),default=0)
            # Exclude ambiguous partial matches.
            if match >= .25 or match < .05:
                # Retain the patch representation.
                rows.append(vec)
                # Use the positive overlap cutoff.
                targets.append(int(match >= .25))
    # Return arrays separately from image-level records.
    return np.asarray(rows,dtype=float),np.asarray(targets),val,test,fresh


# Learn a linear phone verifier.
def fit(x,y):
    # Stabilize dimensions with very low variance.
    mean, std = x.mean(0), x.std(0).clip(.05)
    # Normalize using only training statistics.
    a = (x-mean)/std
    # Start with a neutral feature contribution.
    weights = np.zeros(a.shape[1])
    # Initialize the log odds.
    bias = 0.
    # Compensate for excess background crops.
    balance = len(y)/(2*np.bincount(y)[y])
    # Optimize the logistic objective.
    for _ in range(400):
        # Avoid numerical overflow in the sigmoid.
        prob = 1/(1+np.exp(-np.clip(a@weights+bias,-40,40)))
        # Weight mistakes by class frequency.
        diff = (prob-y)*balance
        # Apply regularization and the feature gradient.
        weights -= .008*(a.T@diff/len(y)+.3*weights)
        # Adjust the intercept independently.
        bias -= .1*diff.mean()
    # Convert weights to raw feature units.
    weights /= std
    # Absorb the feature mean into the offset.
    return dict(weights=weights, bias=bias-mean@weights)


# Measure image flags and localization separately.
def evaluate(records, model=None):
    # Initialize all counters for this split.
    hits = fp = boxes = labeled = detected = 0
    # Review each image once.
    for name, baseline, boxes_in, features, truth in records:
        # Start from the original detections.
        phones = baseline
        # Consider a rescue only when the detector missed everything.
        if model is not None and not phones:
            # Select the strongest acceptable patch.
            phones = choose(model,features,boxes_in)
        # Count positive images with any detection.
        hits += int(bool(phones) and bool(truth))
        # Count negative images with any detection.
        fp += int(bool(phones) and not truth)
        # Count boxes even when several belong to one image.
        boxes += len(phones)
        # Count all annotated objects.
        labeled += len(truth)
        # Avoid mutating shared validation labels.
        remaining = truth.copy()
        # Match predictions individually.
        for box in phones:
            # Select the largest overlap among unused labels.
            best = max(remaining, key=lambda b: overlap(box,b), default=None)
            # Require at least half overlap by intersection over union.
            if best and overlap(box,best) >= .5:
                # Record a successful localization.
                detected += 1
                # Prevent reuse of the same ground truth.
                remaining.remove(best)
    # Count labeled positive images.
    positives = sum(bool(r[-1]) for r in records)
    # Return image counts and box F1.
    return dict(positive_images=positives, negative_images=len(records)-positives,
                flagged_positives=hits, flagged_negatives=fp, predicted_boxes=boxes,
                matched_boxes=detected, labeled_boxes=labeled,
                box_f1=2*detected/max(1,boxes+labeled))


# Select evaluation-only or full training mode.
def train(check):
    # Load the partitions for this run.
    x,y,val,test,fresh = extract(check)
    # Use saved parameters without overwriting them.
    if check:
        # Read the local verifier.
        with np.load(MODELS/"phone.npz") as data:
            # Retain parameters after closing the file.
            model = dict(data)
        # Verify development test membership.
        if sorted(model["test_files"].tolist()) != sorted(r[0] for r in test):
            # Reject a different test partition.
            raise ValueError("Test archive does not match the trained model")
    else:
        # Report background and device crop counts.
        print("Candidate counts",np.bincount(y))
        # Fit using the training rows.
        model = fit(x,y)
        # Rank cutoffs on validation records only.
        def quality(t):
            # Simulate fallback behavior at this threshold.
            result = evaluate(val, dict(model,threshold=t))
            # Subtract false alarms from positive flags.
            net_hits = result["flagged_positives"] - result["flagged_negatives"]
            # Balance localization and image-level decisions.
            return (result["box_f1"] + net_hits/len(val), t)
        # Choose the highest ranked validation cutoff.
        _, threshold = max(quality(t) for t in np.arange(-1,5,.1))
        # Persist the threshold and test identities.
        model.update(threshold=threshold, test_files=[r[0] for r in test])
        # Show the validation comparison.
        print("Validation",threshold,evaluate(val),evaluate(val,model))
        # Write the phone verifier weights.
        np.savez(MODELS/"phone.npz", **model)
    # Compare held-out performance with the baseline.
    result = dict(baseline=evaluate(test), trained=evaluate(test,model))
    # Handle additional evaluation images when available.
    if fresh:
        # Report this group independently.
        result.update(fresh_baseline=evaluate(fresh), fresh_trained=evaluate(fresh,model))
    # Prepare the report destination.
    REPORTS.mkdir(exist_ok=True)
    # Write machine-readable benchmark results.
    (REPORTS/"phone.json").write_text(json.dumps(result,indent=2))
    # Echo the summary to the console.
    print(result)


# Run training only as a command.
if __name__ == "__main__":
    # Configure the command interface.
    parser = argparse.ArgumentParser()
    # Allow evaluation without fitting.
    parser.add_argument("--check",action="store_true")
    # Dispatch to the selected mode.
    train(parser.parse_args().check)
