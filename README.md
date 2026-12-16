<div align="center">
  <a href="https://primevertexstudio.com/">
    <img src="docs/brand/prime-vertex-studio.png" alt="Prime Vertex Studio" width="360">
  </a>
  <h1>AI Surveillance System</h1>
  <p>Review live camera feeds and recorded video for possible phone use, smoking, and fights.</p>
  <p>
    <img alt="Python" src="https://img.shields.io/badge/Python-3-0084F0?style=flat-square">
    <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-4.10%2B-0084F0?style=flat-square">
    <img alt="Detector NanoDet-Plus" src="https://img.shields.io/badge/Detector-NanoDet--Plus-0084F0?style=flat-square">
    <img alt="Status Prototype" src="https://img.shields.io/badge/Status-Prototype-243449?style=flat-square">
  </p>
  <p><a href="#quick-start">Quick start</a> &nbsp; &bull; &nbsp; <a href="#how-alerts-work">Alert logic</a> &nbsp; &bull; &nbsp; <a href="#evaluate-the-models">Evaluation</a> &nbsp; &bull; &nbsp; <a href="#training">Training</a></p>
</div>

## Quick start

With the bundled models and Python installed, double-click **Run.cmd** to open the default webcam in full screen. To review a recording, drag the video onto **Run.cmd**. The first launch may need internet access to install OpenCV and NumPy.

| Control | Action |
| --- | --- |
| **F** | Switch between full screen and a window |
| **Q** or **Esc** | Stop the preview and release the camera |

For a first test without a camera, open PowerShell in the project folder and run the sample video.

~~~powershell
.\Run.cmd data\examples\validation.mp4
~~~

<details>
<summary><strong>Manual setup and camera selection</strong></summary>

Run these commands from the project root on Windows. Use camera index 1 for a second camera, or replace it with a quoted file path or RTSP URL.

~~~powershell
python -m venv .runtime
.\.runtime\Scripts\python.exe -m pip install -r requirements.txt
.\.runtime\Scripts\python.exe -m surveillance.monitor --source 1
~~~

For console output without a preview window, add the headless option.

~~~powershell
.\.runtime\Scripts\python.exe -m surveillance.monitor --source data\examples\validation.mp4 --headless
~~~

</details>

## Prepare head-crop proposals

Use the standalone extractor to save padded upper-person crops from original-resolution frames. The crops are proposals for human review, not guaranteed head or ear detections. It reuses person detections and temporary tracks without running or changing phone, smoking, or fight analysis.

~~~powershell
.\.runtime\Scripts\python.exe -m surveillance.crops --source "data\examples\office.mp4" --output "data\head_crops" --session-id "office-session"
~~~

The output directory contains crop images and an appended `manifest.jsonl` with source/session, frame/timestamp, track ID, original dimensions, person/crop boxes, and crop filename. At most one crop per track is saved per second by default; use `--interval` to change that limit. For a live camera, use `--source 0`.

## How alerts work

The monitor processes frames locally, draws detection boxes, and prints the frame number when an alert begins. It does not record camera footage or identify employees.

| Signal | What triggers it | What to review |
| --- | --- | --- |
| Possible phone use | [NanoDet-Plus](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet) finds a phone centered in the upper 80% of a person's box and associates it with the closest non-ambiguous current person track across multiple frames. | A nearby phone may belong to someone else. Check whether the person is handling it. |
| Possible smoking | A classifier scores the upper-body crop using [MobileNetV2](https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet) features. | Check for a visible cigarette. Eating and similar gestures can trigger alerts. |
| Possible fight | A scene classifier compares features from five frames sampled about 250 milliseconds apart. | Review the whole interaction. The training label covers a range of violent scenes. |

Phone use and smoking alerts require at least three consecutive detections over 0.4 seconds on overlapping person boxes. The fight alert applies to the entire scene.

Person tracks use temporary IDs local to each monitor instance; they are not employee identities and are not displayed. Tracks are retained for up to 0.6 seconds by default after a missed detection, then expire; callers can configure this with `Monitor(track_max_age=seconds)`. Phone association uses current person detections only and is left unassigned when the nearest candidates are ambiguous. IDs may still switch when people overlap or remain occluded.

**Review every alert manually.** Validate performance on authorized footage from the intended camera before using this prototype in a workplace. An alert alone cannot establish misconduct.

## Evaluate the models

After setup, run the checker without opening a camera or retraining the models.

~~~powershell
.\.runtime\Scripts\python.exe check_accuracy.py
~~~

Each run replaces `reports/accuracy.json`. The report includes sample counts, true and false predictions, precision, recall, and F1. Check the recorded threshold when comparing runs.

### Reference results

These results use the original sample models at the default classifier threshold of **0.80**.

| Classifier | Held-out sample | Accuracy | Positive cases detected |
| --- | ---: | ---: | ---: |
| Smoking | 40 images | 75% | 10 of 20 |
| Fight | 20 clips | 90% | 8 of 10 |

The smoking test uses whole images, while the live monitor uses crops. The fight test samples the middle of each clip. The samples favor smaller files and may contain related scenes across splits. These scores measure the classifiers on that sample and cannot predict live alert accuracy.

**Person and phone detection** uses three manually annotated [Unsplash](https://unsplash.com/) photos. At 0.35 confidence and 0.50 intersection over union, NanoDet matched 5 of 9 people and missed both phones. This small check highlights missed detections. The checker reports box precision, recall, and F1 because true negatives have no fixed count for object detection. Phone use has no separate labeled activity test.

<details>
<summary><strong>Compare thresholds, add annotations, or run software tests</strong></summary>

~~~powershell
.\.runtime\Scripts\python.exe check_accuracy.py --threshold 0.6
.\.runtime\Scripts\python.exe -m unittest discover -v
~~~

Changing the checker threshold leaves live settings unchanged. A null metric means the value is undefined.

To evaluate another set of photos, copy the format in [boxes.json](data/evaluation/boxes.json). For each image, label every person and phone using pixel coordinates in the order left, top, width, height. Use an empty array for an absent class. Image paths resolve relative to the annotation file. Pass the new file with `--annotations`.

</details>

## Training

The included classifiers use samples from Kaggle's [Cigarette Smoker Detection](https://www.kaggle.com/datasets/vitaminc/cigarette-smoker-detection) and [Real Life Violence Situations](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) datasets.

**Back up the current weights before retraining.** Each command replaces the corresponding classifier and its held-out filename list. Keep the matching ZIP archive for evaluation.

~~~powershell
.\.runtime\Scripts\python.exe -m surveillance.train smoking --archive data/archives/smoking-sample.zip
.\.runtime\Scripts\python.exe -m surveillance.train fight --archive data/archives/fight-sample.zip
~~~

To rebuild the sample archives, run `python -m tools.subset smoking 100` and `python -m tools.subset fight 50` in the activated environment. Retrain after changing the samples. For full downloads and training, run `python -m tools.prepare` with several GB of free space. Check dataset permissions before redistribution.

## Project guide

| Location | Contents |
| --- | --- |
| [surveillance/](surveillance/) | Inference, feature extraction, model training, and shared paths |
| [check_accuracy.py](check_accuracy.py) | Evaluation of saved models and annotated photos |
| `models/` | ONNX networks and trained classifier weights |
| `data/` | Evaluation photos, sample videos, dataset archives, and download cache |
| [tools/](tools/) | Dataset preparation and download utilities |
| [tests/](tests/) | Inference and evaluation tests |
| `reports/`, `logs/`, `dist/` | Evaluation output, download logs, and packaged releases |

---

<div align="center">
  <strong><a href="https://primevertexstudio.com/">Prime Vertex Studio</a></strong>
</div>
