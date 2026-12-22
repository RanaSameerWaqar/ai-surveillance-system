# Parse command-line options and display usage help.
import argparse
# Keep shuffled training splits reproducible.
import random
# Isolate temporary files and handle cleanup.
import tempfile
# Read or write compressed dataset archives.
import zipfile
# Build portable filesystem paths.
from pathlib import Path

# Use OpenCV image and video operations.
import cv2
# Use vectorized image and model calculations.
import numpy as np

# Share standard project directories.
from .paths import ARCHIVES, MODELS
# Reuse feature extraction and scoring helpers.
from .features import Encoder, temporal


# Extract one image or video feature vector.
def sample(archive, name, encoder, task):
    # Read the member directly from its ZIP.
    data = archive.read(name)
    # Handle still images separately.
    if task == "smoking":
        # Decode compressed bytes as BGR.
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        # Skip corrupt images.
        return encoder(frame) if frame is not None else None
    # Isolate the video decoder's input.
    with tempfile.TemporaryDirectory() as folder:
        # Preserve the codec suffix without trusting archive paths.
        path = Path(folder) / ("clip" + Path(name).suffix)
        # Materialize a single clip.
        path.write_bytes(data)
        # Open the local temporary file.
        cap = cv2.VideoCapture(str(path))
        # Keep the file open only while decoding.
        try:
            # Use the source rate when available.
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            # Center the sample window in the clip.
            start = max(0, int((cap.get(cv2.CAP_PROP_FRAME_COUNT) - fps) / 2))
            # Seek to the start of that window.
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            # Accumulate evenly spaced embeddings.
            seq = []
            # Include both endpoints of a one-second interval.
            for i in range(round(fps) + 1):
                # Stop when no more frames exist.
                if not cap.grab():
                    # End early for truncated videos.
                    break
                # Sample roughly every quarter second.
                if i == round(len(seq) * fps / 4):
                    # Decode only requested frames.
                    ok, frame = cap.retrieve()
                    # Check decoder success.
                    if ok:
                        # Embed this frame with MobileNet.
                        seq.append(encoder(frame))
            # Require the same five samples used at runtime.
            return temporal(seq) if len(seq) == 5 else None
        finally:
            # Close the decoder before deleting its temporary file.
            cap.release()


# Fit and export a binary classifier.
def fit(x, y, task, names, archive_path):
    # Use double precision for optimization.
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y)
    # Build an independent holdout mask.
    test = np.zeros(len(y), dtype=bool)
    # Split each class separately.
    for value in (0, 1):
        # Find examples belonging to this class.
        indices = np.flatnonzero(y == value)
        # Reserve about one fifth after shuffling.
        test[indices[:max(1, round(len(indices)*.2))]] = True
    # Exclude evaluation rows from training.
    a, c = x[~test], y[~test]
    # Learn normalization from training rows only.
    mean, std = a.mean(0), a.std(0).clip(.001)
    # Standardize the training features.
    a = (a - mean) / std
    # L2 regularized logistic regression, balanced by class.
    weight = len(c) / (2 * np.bincount(c)[c])
    # Initialize one coefficient per feature.
    w = np.zeros(a.shape[1])
    # Start with even prior odds.
    bias = 0.
    # Use a fixed optimization budget.
    for epoch in range(300):
        # Bound logits for stable sigmoid evaluation.
        prob = 1 / (1 + np.exp(-np.clip(a @ w + bias, -60, 60)))
        # Scale errors by class balance.
        diff = (prob - c) * weight
        # Reduce step size over training.
        step = .015 / (1 + epoch / 100)
        # Apply the gradient and L2 penalty.
        w -= step * (a.T @ diff / len(c) + .25 * w)
        # Update the unregularized intercept.
        bias -= step * diff.mean()
    # Fold scaling into the exported coefficients.
    w /= std
    # Fold centering into the intercept.
    bias -= mean @ w
    # Evaluate on untouched features.
    logits = x[test] @ w + bias
    # Recover the matching held-out labels.
    d = y[test]
    # Compare permissive and stricter cutoffs.
    for threshold in (.5, .8):
        # Convert probability thresholds to log odds.
        predicted = logits >= np.log(threshold / (1-threshold))
        # Arrange counts by truth and decision.
        print("threshold", threshold, "rows actual, columns predicted",
              np.bincount(2*d + predicted, minlength=4).reshape(2, 2))
    # Report split sizes.
    print("trained", len(c), "held out", len(d))
    # Ensure the model destination exists.
    MODELS.mkdir(exist_ok=True)
    # Stage the new weights separately.
    temp = MODELS / (task + ".tmp.npz")
    # Keep exact evaluation filenames beside the fitted parameters.
    np.savez(temp, weights=w, bias=bias, train_count=len(c), test_count=len(d),
             holdout=np.asarray(names)[test], truth=d, archive=Path(archive_path).name)
    # Publish the model only after serialization.
    temp.replace(MODELS / (task + ".npz"))


# Collect labeled examples for a task.
def train(task, limit, archive_path=None, extra_negatives=None):
    # Reuse a single feature network.
    encoder = Encoder()
    # Recognize known class directory names.
    labels = ({"notsmoking": 0, "nonsmoking": 0, "smoking": 1} if task == "smoking"
              else {"nonviolence": 0, "violence": 1})
    # Make sample ordering reproducible.
    rng = random.Random(42)
    # Pair extracted features with target labels.
    x, y = [], []
    # Allow an alternative input ZIP.
    archive_path = archive_path or ARCHIVES / (task + ".zip")
    # Retain member names for reproducible evaluation.
    files = []
    # Close the archive after reading samples.
    with zipfile.ZipFile(archive_path) as archive:
        # Separate positives and negatives.
        groups = [[], []]
        # Track duplicate archive entries by checksum.
        seen = set()
        # Inspect members without extracting everything.
        for name in archive.namelist():
            # Restrict processing to supported media.
            if not name.lower().endswith((".jpg", ".jpeg", ".png", ".mp4", ".avi")):
                # Ignore metadata and directories.
                continue
            # Normalize folder punctuation and case.
            folder = "".join(c for c in Path(name).parent.name.lower() if c.isalpha())
            # Use the stored ZIP checksum.
            crc = archive.getinfo(name).CRC
            # Require a known folder and unseen content.
            if folder in labels and crc not in seen:
                # Reserve this checksum.
                seen.add(crc)
                # Assign the member to its class.
                groups[labels[folder]].append(name)
        # Process both class groups.
        for label, names in enumerate(groups):
            # Shuffle before limiting and splitting.
            rng.shuffle(names)
            # Show available samples for each label.
            print(task, label, len(names), "available", flush=True)
            # Apply the optional per-class limit.
            for name in names[:limit]:
                # Extract the appropriate feature representation.
                row = sample(archive, name, encoder, task)
                # Exclude undecodable samples.
                if row is not None:
                    # Keep filenames aligned with features.
                    files.append(name)
                    # Append this feature vector.
                    x.append(row)
                    # Append its class label.
                    y.append(label)
                # Limit progress output on large datasets.
                if len(y) % 100 == 0:
                    # Report feature extraction progress.
                    print(len(y), "processed", flush=True)
        # Office negatives from the authorized main stream reduce room false alarms.
        if task == "smoking" and extra_negatives:
            folder = Path(extra_negatives)
            extras = sorted(p for p in folder.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            print("smoking extra negatives", len(extras), flush=True)
            for path in extras[:limit]:
                frame = cv2.imread(str(path))
                if frame is None:
                    continue
                files.append(path.name)
                x.append(encoder(frame))
                y.append(0)
    # Require training and test examples for both labels.
    if min(y.count(0), y.count(1)) < 5:
        # Suggest checking folder structure and codecs.
        raise ValueError("Insufficient samples. Check class folders and video codecs.")
    # Fit using only successfully decoded samples.
    fit(x, y, task, files, archive_path)


# Keep the module importable for evaluation.
if __name__ == "__main__":
    # Set up the training command.
    parser = argparse.ArgumentParser()
    # Restrict task names to supported classifiers.
    parser.add_argument("task", choices=["smoking", "fight", "phone"])
    # Allow small development runs.
    parser.add_argument("--limit", type=int, help="maximum samples per class")
    # Support custom archive paths.
    parser.add_argument("--archive")
    # Add unlabeled room crops as smoking negatives.
    parser.add_argument("--extra-negatives", type=Path)
    # Evaluate the phone verifier without fitting.
    parser.add_argument("--check", action="store_true")
    # Parse the requested training configuration.
    args = parser.parse_args()
    if args.task == "phone":
        from .train_phone import train as train_phone
        train_phone(args.check)
    else:
        # Start feature extraction and fitting.
        train(args.task, args.limit, args.archive, args.extra_negatives)
