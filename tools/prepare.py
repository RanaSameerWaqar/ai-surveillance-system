"""Run from the project directory after installing requirements."""
from pathlib import Path
import subprocess
import sys
import zipfile
import cv2


def fetch(name, url):
    target = Path("models" if name.endswith(".onnx") else "data/archives") / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temp = str(target) + ".part"
        subprocess.run(["curl.exe", "-fL", "--retry", "3", "-o", temp, url], check=True)
        Path(temp).replace(target)
    if name.endswith(".zip"):
        if not zipfile.is_zipfile(target):
            raise ValueError(f"{name} is incomplete or Kaggle requires manual sign-in")
    else:
        cv2.dnn.readNet(str(target))


if __name__ == "__main__":
    fetch("detector.onnx", "https://huggingface.co/opencv/object_detection_nanodet/resolve/main/object_detection_nanodet_2022nov.onnx")
    fetch("features.onnx", "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-7.onnx")
    failures = []
    for task, slug in [
        ("smoking", "vitaminc/cigarette-smoker-detection"),
        ("fight", "mohamedmustafa/real-life-violence-situations-dataset"),
    ]:
        try:
            fetch(task + ".zip", "https://www.kaggle.com/api/v1/datasets/download/" + slug)
            subprocess.run([sys.executable, "-m", "surveillance.train", task], check=True)
        except Exception as error:
            failures.append((task, str(error)))
    if failures:
        raise SystemExit(str(failures))
