<div align="center">
  <a href="https://primevertexstudio.com/">
    <img src="docs/brand/prime-vertex-studio.png" alt="Prime Vertex Studio" width="360">
  </a>
  <h1>AI Surveillance System</h1>
  <p>Review live camera feeds and recorded video for people, phone use, smoking, fights, and close-contact harassment cues.</p>
  <p>
    <img alt="Python" src="https://img.shields.io/badge/Python-3-0084F0?style=flat-square">
    <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-4.10%2B-0084F0?style=flat-square">
    <img alt="Detector YOLO11n" src="https://img.shields.io/badge/Detector-YOLO11n-4a5562?style=flat-square">
    <img alt="Status Prototype" src="https://img.shields.io/badge/Status-Prototype-4a5562?style=flat-square">
  </p>
  <p><a href="#quick-start">Quick start</a> &nbsp; &bull; &nbsp; <a href="#event-snapshots">Snapshots</a> &nbsp; &bull; &nbsp; <a href="#how-alerts-work">Alert logic</a> &nbsp; &bull; &nbsp; <a href="#evaluate-the-models">Evaluation</a> &nbsp; &bull; &nbsp; <a href="#training">Training</a></p>
</div>

## Quick start

**Run.cmd saves event photos by default.** With Python and the bundled models installed, double-click **Run.cmd** to open the default webcam in full screen. To review a recording, drag the video onto **Run.cmd**. The first launch may need internet access to install OpenCV and NumPy.

| Control | Action |
| --- | --- |
| **F** | Switch between full screen and a window |
| **Q** or **Esc** | Stop the preview and release the camera |

### Test without saving photos

After setup, open PowerShell in the project folder. The first command plays the sample video without opening your camera. The second opens the webcam. Both disable snapshot saving for that session.

~~~powershell
.\.runtime\Scripts\python.exe -m surveillance.monitor --source data\examples\validation.mp4 --no-snapshots
.\.runtime\Scripts\python.exe -m surveillance.monitor --source 0 --no-snapshots
~~~

<details>
<summary><strong>Manual setup and camera selection</strong></summary>

Run these commands from the project root on Windows. Use camera index 1 for a second camera, or replace it with a quoted file path or RTSP URL.

~~~powershell
python -m venv .runtime
.\.runtime\Scripts\python.exe -m pip install -r requirements.txt
.\.runtime\Scripts\python.exe -m surveillance.monitor --source 1 --no-snapshots
~~~

For console output without a preview window, add the headless option.

~~~powershell
.\.runtime\Scripts\python.exe -m surveillance.monitor --source data\examples\validation.mp4 --headless --no-snapshots
~~~

</details>

## Event snapshots

SAP Room saves phone evidence only after three supported grip observations in the last five analysis passes, including the current pass. A phone box alone does not trigger a photo. The room requires a visible wrist supporting the phone above desk level. Contact with computer equipment resets confirmation. A wrist just inside a laptop edge can qualify only when both visible hands support a compact phone outside the equipment, and the detector reports high confidence or agreement across views. A nearby colleague can still qualify independently.

A head-only preview box can guide a closer pose scan. It cannot trigger a photo. The dashboard checks a crop containing both wrists for people holding phones beside a laptop.

Room phone photos include the tracked person and associated phone, with a timestamp above the crop. Overlapping subjects can still appear. Review each capture for errors. Hidden hands, small objects and computer equipment outside the camera view can cause misses or false alerts.

The monitor creates the event folders below automatically. To clear saved photos, stop the monitor and remove the JPEG files inside those folders. The folders can stay in place. The standalone crop extractor writes to its own output folder and is independent of the monitor.

The public photos in `data/evaluation/` are labeled inputs for the accuracy checker. Running the checker does not open the webcam or save event photos.

The monitor saves a JPEG on the first qualifying alert and again after **60 seconds** if the alert remains active. A countdown shows the next eligible capture. Each temporary track has an independent clock for each category. A lost track can return under a new number, and restarting the application resets timers. These IDs do not identify people across sessions.

| Folder under the project root | Trigger |
| --- | --- |
| `avidence/phone_use/` | Sustained possible phone use |
| `avidence/smoking/` | Sustained possible smoking |
| `avidence/fighting/` | Possible fight, with one timer for the whole scene |
| `avidence/harassment/` | Repeated close-range hand contact, with one timer for the whole scene |

Brief phone proximity and hand movements alone do not trigger photos. The image caption includes the event, track or scene, and date and time. Cameras use the computer's local clock at frame acquisition. Recorded files use elapsed video time for cooldowns. Without a known recording start, the caption marks the review date and video offset. To show the original event date, supply the actual first-frame timestamp. The following example enables snapshot saving. Replace the timestamp with the actual start of your recording.

~~~powershell
.\.runtime\Scripts\python.exe -m surveillance.monitor --source data/examples/validation.mp4 --recording-start "2026-12-16T09:00:00+05:00"
~~~

Use `--cooldown 90` to change the interval or `--no-snapshots` for preview only. Headless runs also save photos unless disabled. The local folder is excluded from Git. Photos may include bystanders, remain until removed, and can reflect false alarms. Restrict access and review alerts before acting on them.

## Prepare head-crop proposals

Use the standalone extractor to save padded upper-person crops from original-resolution frames. The crops are proposals for human review, not guaranteed head or ear detections. It reuses person detections and temporary tracks without running or changing phone, smoking, or fight analysis.

~~~powershell
.\.runtime\Scripts\python.exe -m surveillance.crops --source "data\examples\office.mp4" --output "data\head_crops" --session-id "office-session"
~~~

The output directory contains crop images and an appended `manifest.jsonl` with source/session, frame/timestamp, track ID, original dimensions, person/crop boxes, and crop filename. At most one crop per track is saved per second by default; use `--interval` to change that limit. For a live camera, use `--source 0`.

## How alerts work

The monitor processes frames locally, draws detection boxes, and prints the frame number when an alert begins. It saves local event snapshots by default. It does not identify employees or save continuous video.

| Signal | What triggers it | What to review |
| --- | --- | --- |
| Possible phone use | A detected device must stay close to a visible hand and show grip or coordinated motion on one tracked person. | Check the image for an actual device. A visible phone does not prove what its owner is doing. |
| Possible smoking | A classifier scores the upper-body crop using [MobileNetV2](https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet) features. | Check for a visible cigarette. Eating and similar gestures can trigger alerts. |
| Possible fight | A scene classifier compares features from five frames sampled about 250 milliseconds apart. | Review the whole interaction. The training label covers a range of violent scenes. |
| Possible harassment | Two tracked people stay close, at least one is moving, and a hand stays near the other person's head or torso across several frames. | Review the interaction. Sitting close, handing papers, or a handshake should not be treated as a finding. |

Phone alerts require at least three device observations in five live camera frames or four analyzed file frames over at least 0.4 seconds, with handling cues in at least two. A phone lying near someone or an isolated hand gesture should not create a usage event. Smoking and fight alerts also check pose and motion when the pose model is available.

### Seated people in a shared room

The SAP Room dashboard can read the recorder's main stream (channel suffix 01) on CPU. It caps the preview at 512 pixels wide and samples up to 1280 pixels wide for detection and snapshots. Overlapping tiles alternate between room sides. Only fresh wrist measurements contribute to phone alerts. The local review console shows the live feed, people and phone counts, inference time, and the snapshot library. The phone check can recognize an upright phone supported near the lower edge or a landscape phone between both hands. It rejects ambiguous ownership and device centers inside detected laptop, mouse or keyboard regions. Overlap with a computer can hide a real phone.

For smoking, the live monitor looks for repeated hand-to-mouth approaches and scores a crop around the face and hand. Nearby phones, cups and bottles suppress the smoking check. A gesture alone cannot establish smoking.

Review stills under `avidence/phone_use/` and `avidence/smoking/`. The 60-second cooldown applies separately to each temporary track and category. Check positive examples and ordinary typing, mouse use, drinking and idle hands under the room's actual lighting. Accuracy on the training datasets does not measure performance in this room.

Person tracks use temporary IDs local to each monitor instance; they are not employee identities and are not displayed. Live camera tracks are retained for 1.2 seconds and file tracks for 0.6 seconds after a missed detection, then expire; callers can configure this with `Monitor(track_max_age=seconds)`. Phone association uses current person detections only and is left unassigned when the nearest candidates are ambiguous. IDs may still switch when people overlap or remain occluded.

**Review every alert manually.** Validate performance on authorized footage from the intended camera before using this prototype in a workplace. An alert alone cannot establish misconduct.

## Evaluate the models

After setup, run the checker without opening a camera or retraining the models.

~~~powershell
.\.runtime\Scripts\python.exe -m surveillance.evaluate
~~~

Each run replaces `reports/accuracy.json`. The report includes sample counts, true and false predictions, precision, recall, and F1. Check the recorded threshold when comparing runs.

### Reference results

These results use the current sample models at the default classifier threshold of **0.80**. Smoking training also used office upper-body negatives from the authorized main stream.

| Classifier | Held-out sample | Accuracy | Positive cases detected |
| --- | ---: | ---: | ---: |
| Smoking | 43 images | 77% | 11 of 20 |
| Fight | 20 clips | 90% | 8 of 10 |

The smoking test uses whole images, while the live monitor uses crops. The fight test samples the middle of each clip. The samples favor smaller files and may contain related scenes across splits. These scores measure the classifiers on that sample and cannot predict live alert accuracy.

### Phone detection

The monitor combines NanoDet-Plus with the [YOLO11n detector and pose models](https://huggingface.co/unileon-robotics/YOLO11-ONNX/tree/main). The auxiliary ONNX exports are marked AGPL-3.0 and use 480 by 640 input. To restore missing auxiliary files, run the following from the project root.

~~~powershell
.\.runtime\Scripts\python.exe -m tools.phone_models
~~~

People come from the pretrained YOLO11n-pose model and the pretrained YOLO11n person class. Live CCTV also searches overlapping room tiles, where distant or partly turned people are easier to see. When pose landmarks are hidden, a YOLO11n person box can still mark that occupant. Chair-like pose shapes stay rejected unless a face is visible or YOLO11n also marks a person in that place. Phones come from the YOLO11n cell-phone class, with NanoDet as a fallback and the local crop classifier only for uncertain boxes. The SAP Room preview draws a phone only when a visible hand supports it. Upright chest-height phones can qualify with a side grip and raised forearm. Screen and laptop detections suppress overlapping device boxes. The monitor checks the full frame, enlarged wrist crops, and overlapping room tiles on the 1280-wide analysis view. It uses competing object classes and detected computer equipment to screen out likely laptop, keyboard and mouse mistakes. Phone use requires the pose models. Without them the monitor can show device boxes but cannot establish handling. The filters may miss small or occluded phones, especially near a laptop or when a wrist is hidden.

The classifier used 96 images for training and 24 for validation from [IITR on Kaggle](https://www.kaggle.com/datasets/lakshyataragi/mobilephoneusagedatasetiitr). Another 30 development images informed the choice of method. On 20 additional images, the original detector flagged 0 of 10 positive images and 1 of 10 negatives. The new version flagged 4 positives and 2 negatives. Only 2 of 10 labeled boxes matched at 0.50 IoU. Some annotations include hands. The sample favors small files and may include related scenes. Actual phone use requires separate activity labels.

Run the phone benchmark with the bundled archive. It writes reports/phone.json. The fresh results refer to those last 20 images.

~~~powershell
.\.runtime\Scripts\python.exe -m surveillance.train phone --check
~~~

To recreate the archive if missing, run the first command below. The second retrains and replaces the local phone weights.

~~~powershell
.\.runtime\Scripts\python.exe -m tools.subset phone 85
.\.runtime\Scripts\python.exe -m surveillance.train phone
~~~

<details>
<summary><strong>Compare thresholds, add annotations, or run software tests</strong></summary>

~~~powershell
.\.runtime\Scripts\python.exe -m surveillance.evaluate --threshold 0.6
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
.\.runtime\Scripts\python.exe -m surveillance.train smoking --archive data/archives/smoking-sample.zip --extra-negatives data/cache/room/negatives
.\.runtime\Scripts\python.exe -m surveillance.train fight --archive data/archives/fight-sample.zip
.\.runtime\Scripts\python.exe -m surveillance.train phone
~~~

To rebuild the sample archives, run `python -m tools.subset smoking 100` and `python -m tools.subset fight 50` in the activated environment. Retrain after changing the samples. For full downloads and training, run `python -m tools.prepare` with several GB of free space. Check dataset permissions before redistribution.

## Project guide

| Location | Contents |
| --- | --- |
| [surveillance/](surveillance/) | Capture, inference, training, evaluation, dashboard, and shared paths |
| [surveillance/evaluate.py](surveillance/evaluate.py) | Evaluation of saved models and annotated photos |
| `models/` | ONNX networks and trained classifier weights |
| `data/` | Evaluation photos, sample videos, dataset archives, and download cache |
| [tools/](tools/) | Dataset preparation, camera checks, and dashboard stop helpers |
| [tests/](tests/) | Inference and evaluation tests |
| `reports/`, `logs/`, `dist/` | Evaluation output, download logs, and packaged releases |

Root `check_accuracy.py`, `check_camera.py`, `train.py`, and `surveillance/train_phone.py` remain as thin compatibility wrappers.

---

<div align="center">
  <strong><a href="https://primevertexstudio.com/">Prime Vertex Studio</a></strong>
</div>

## Evidence dashboard

For an optional local Hikvision live view, follow the [camera setup guide](docs/camera.md).

| Camera | Start | Restart | Stop |
| --- | --- | --- | --- |
| SAP Room | Dashboard.cmd | RestartDashboard.cmd | StopDashboard.cmd |
| Laptop webcam | WebcamDashboard.cmd | RestartWebcamDashboard.cmd | StopWebcamDashboard.cmd |

Double-click the start file and keep its console open. Closing the browser tab
leaves detection running. Use the corresponding stop file to release the camera.
Run one dashboard at a time to reduce laptop load.

The webcam dashboard requests 640 × 480, limits output to 15 fps and defaults to camera 0.
To try another camera, run `.\WebcamDashboard.cmd 1` in PowerShell. Close Run.cmd
first if it already uses that webcam. No SAP Room credentials are needed.

Only the webcam saves a startup photo. Both dashboards show live video, people and inference timing, and save
timestamped snapshots for phone use, smoking, fighting and harassment cues. Repeat captures
for the same person and event have a 60-second cooldown. The webcam stores
its own startup, phone_use, smoking, fighting and harassment folders under **avidence/webcam/**.
Filter the gallery by category or open a photo to review or download it.
Deleting photos in either dashboard affects only that dashboard's library.
