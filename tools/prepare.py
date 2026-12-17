"""Run from the project directory after installing requirements."""
# Build portable filesystem paths.
from pathlib import Path
# Run external download or training commands.
import subprocess
# Access command arguments and process settings.
import sys
# Read or write compressed dataset archives.
import zipfile
# Use OpenCV image and video operations.
import cv2


# Download and validate one project asset.
def fetch(name, url):
    # Separate network weights from datasets.
    target = Path("models" if name.endswith(".onnx") else "data/archives") / name
    # Create the appropriate parent directory.
    target.parent.mkdir(parents=True, exist_ok=True)
    # Reuse completed downloads.
    if not target.exists():
        # Use a temporary extension while transferring.
        temp = str(target) + ".part"
        # Fail on HTTP errors and retry transient failures.
        subprocess.run(["curl.exe", "-fL", "--retry", "3", "-o", temp, url], check=True)
        # Publish the completed transfer.
        Path(temp).replace(target)
    # Check the expected container type.
    if name.endswith(".zip"):
        # Reject invalid dataset archives.
        if not zipfile.is_zipfile(target):
            # Explain how to recover a failed Kaggle response.
            raise ValueError(f"{name} is incomplete or Kaggle requires manual sign-in")
    else:
        # Confirm OpenCV can parse model weights.
        cv2.dnn.readNet(str(target))


# Perform network operations only on direct invocation.
if __name__ == "__main__":
    # Verify the optional phone and pose networks.
    from tools.phone_models import install
    # Verify phone and pose networks.
    install()
    # Retrieve NanoDet for general detection.
    fetch("detector.onnx", "https://huggingface.co/opencv/object_detection_nanodet/resolve/main/object_detection_nanodet_2022nov.onnx")
    # Retrieve MobileNet for feature extraction.
    fetch("features.onnx", "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-7.onnx")
    # Collect independent failures without skipping other tasks.
    failures = []
    # Pair each training task with its public Kaggle dataset.
    for task, slug in [
        ("smoking", "vitaminc/cigarette-smoker-detection"),
        ("fight", "mohamedmustafa/real-life-violence-situations-dataset"),
    ]:
        # Isolate failures to one task.
        try:
            # Fetch the labeled archive.
            fetch(task + ".zip", "https://www.kaggle.com/api/v1/datasets/download/" + slug)
            # Use the current Python environment for training.
            subprocess.run([sys.executable, "-m", "surveillance.train", task], check=True)
        except Exception as error:
            # Preserve task-specific error details.
            failures.append((task, str(error)))
    # Check whether any task failed.
    if failures:
        # Return a nonzero status with the collected errors.
        raise SystemExit(str(failures))
