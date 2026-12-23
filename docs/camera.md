# Local Hikvision setup

The dashboard can process one authorized recorder channel on this computer.
It uses the existing Python, OpenCV and NumPy environment. No recorder
settings are changed. Keep the recorder and computer on a trusted private
network. RTSP over TCP does not encrypt video. Do not forward ports or
publish the dashboard. Anyone with access to this local desktop or its
loopback service may be able to view images. Use a trusted single user host.

## Private settings

1. Ask the recorder administrator for a dedicated read only account restricted
   to live viewing on the required channel. Confirm the RTSP port and channel.
   Do not use an administrator account. The application cannot verify the
   privileges assigned by the recorder.
2. Open PowerShell in the folder containing Dashboard.cmd. For a fresh
   checkout follow the model setup in README.md and run the following.

~~~powershell
python -m venv .runtime
.\.runtime\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path .env.camera)) { Copy-Item .env.camera.example .env.camera }
~~~

3. Edit only the root .env.camera in a local editor. This computer already
   has a disabled copy. Restrict access to your Windows account using file
   properties and keep it outside shared storage. Use UTF8 text with one
   KEY=value per line. Values are literal. Do not add quotes, inline comments,
   spaces around the equals sign or URL encoding. Special characters including
   #, = and @ are handled by the loader. Restart the dashboard after edits.

| Setting | Value |
| --- | --- |
| CAMERA_ENABLED | Set true after filling in private values. Set false to disable. |
| CAMERA_NAME | Public display label with letters, numbers and spaces. Never include sensitive details. |
| CAMERA_IP | Recorder IP address alone, without scheme, brackets or port. |
| CAMERA_PORT | Recorder RTSP port, commonly 554. |
| CAMERA_USERNAME | Dedicated live viewer account. |
| CAMERA_PASSWORD | Literal password on one line. |
| CAMERA_CHANNEL | Recorder channel number followed by 01 for main or 02 for substream. |
| CAMERA_PROTOCOL | rtsp |
| CAMERA_RTSP_PATH | Keep /Streaming/Channels/{channel} including the braces. |
| CAMERA_TRANSPORT | tcp by default. Use udp only if needed on a trusted network. |
| CAMERA_RECONNECT_DELAY | Initial retry delay in whole seconds from 1 to 3600. Default 10. |

Channel 1 uses 101 for main and 102 for substream. Channel 2 uses 201 and
202. Start with the substream to reduce CPU load. Confirm the numbering
with the [Hikvision RTSP guide](https://supportusa.hikvision.com/support/solutions/articles/17000129064-how-do-i-get-my-rtsp-stream-).
The backend constructs the address internally. Never paste an authenticated
address into a launcher, browser, command line, screenshot or support ticket.
Verify that the recorder image itself contains no sensitive text overlays.

## Test and start

Close the dashboard server first. Use Ctrl+C in its console. Closing a tab
leaves the server and detection running.

~~~powershell
.\.runtime\Scripts\python.exe -m tools.check_camera
~~~

The test checks the configuration, probes the TCP port, opens the stream
with the configured account, decodes one frame and runs Monitor.analyze.
It does not save images. A decoded frame verifies usable access. OpenCV
cannot distinguish every account failure from a wrong path or unsupported
stream, or prove that anonymous viewing is disabled. Exit code zero means
the analysis call completed. Check model loading messages for missing optional
weights. This check does not measure accuracy or confirm temporal alerts.

~~~powershell
.\Dashboard.cmd
~~~

The browser opens on loopback. Check the display name, Connected status,
moving image and detection boxes. The dashboard process owns the recorder
connection. Opening multiple tabs shares the processed frame. Use one
dashboard instance. Run.cmd remains available for webcam and file use.
You do not need to start it for CCTV.

~~~powershell
.\Run.cmd
.\Run.cmd data\examples\validation.mp4
~~~

Preview and AI workers independently take the latest frame from one connection.
For a CPU-only main-stream setup, select the channel ending in 01. The recorder
still transmits the original video and the laptop decodes it. The worker
skips color conversion on unused frames and sends the browser a preview
up to 512 pixels wide at up to 15 fps. It samples frames up to 1280 pixels
wide for AI and evidence about every 0.85 seconds. For a higher-resolution source, the worker also sends a small, synchronized
crop of the foreground SAP desk to the detectors. The crop stays in memory.
It spans 13.5% to 47% of frame width and the lower 49% of frame height.
If you move the camera, adjust desk_bounds in surveillance/camera.py.
The desk_scan field in /metrics reports crop width, pose count and raw
phone proposals. A proposal alone cannot trigger evidence.

Actual detection speed
depends on CPU load. Analysis uses the newest available frame and skips
older frames. Room annotations expire after 4.5 seconds.

For lower network and decoder load, the channel ending in 02 is still
available. Upscaling this feed cannot recover small details lost at the camera.

The installed ONNX Runtime can accelerate the
YOLO models on CPU. OpenCV remains the fallback. To enable the optional
runtime on another computer run the following command in the project folder.

~~~powershell
.\.runtime\Scripts\python.exe -m pip install onnxruntime
~~~

For a high resolution recorder the worker sends full frames for inference
up to five times per second and sends other frames at preview size. The
optional [head detector](https://huggingface.co/trysem/YOLOv8_head_detector)
checks overlapping views for people behind furniture. A partial view can
receive a person label without becoming a phone, smoking or fight event.
Run the following to install the pinned model files.

~~~powershell
.\.runtime\Scripts\python.exe -m tools.phone_models
~~~

A device box is independent from a phone use alert. The latter requires
visible hand evidence on the same track. Review each snapshot before acting
on it. The snapshot writer saves
annotated JPEGs under avidence in phone_use, smoking, fighting and harassment. The
computer clock supplies live timestamps. No continuous recording is created.
A reconnect starts a new tracking session and resets cooldowns. The library
refreshes every five seconds and includes snapshots from all local sources.

## Git and local privacy

~~~powershell
git check-ignore .env.camera .env recordings/test.mp4 screenshots/test.jpg logs/test.log
git ls-files -- .env.camera .env recordings screenshots avidence logs
git status --short --untracked-files=all
~~~

The first command should list the private paths. The second should print
nothing. The public .env.camera.example should be available to Git.
Review staged filenames with git diff --cached --name-only before pushing.
Ignore rules do not protect files already tracked. If a private file shows
up, remove only its index entry using its exact relative path, for example

~~~powershell
git rm --cached -- .env.camera
git diff --cached --name-status
~~~

Keep the local copy private, commit the removal and ignore rules, and rotate
exposed credentials immediately. Removing a tracked file does not erase
history. Coordinate history cleanup with the repository owner and follow
[GitHub guidance on sensitive data](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository).
Keep backups, footage and diagnostics outside the repository. Never force
add private files. Restrict access to saved images and apply your retention policy.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| No camera panel | Check the filename, CAMERA_ENABLED and restart Dashboard.cmd. |
| Check private camera settings | Check spelling, duplicate keys, channel suffix, literal path placeholder, port and label. |
| Recorder unreachable | Verify authorized LAN access, routing, recorder power and RTSP port with the administrator. |
| Stream unavailable | Stop the dashboard before repeated retries. Verify account permissions, channel, password and codec with the administrator. Test once before restarting. |
| Waiting to reconnect | The worker releases the old stream and retries with increasing delays up to 64 times the initial delay, capped at one hour. Restore connectivity or restart after correction. |
| Camera already in use | Stop the previous dashboard or test. The OS releases the lock on process exit. Do not delete an active lock. |
| Capture stopped | Check OpenCV FFmpeg support and resolution. Try the substream and restart. |
| AI processing failed | Verify model files, environment and write access to avidence. |
| Slow or blank video | Try TCP and the substream. Check the installed decoder and CPU load. |
| Missing snapshots | Check that alerts persist through confirmation, that the cooldown elapsed and that disk space is available. |

Run offline regression tests with the following command.

~~~powershell
.\.runtime\Scripts\python.exe -m unittest discover -v
~~~

## Implementation map

New files include .env.camera locally, .env.camera.example, surveillance/camera.py
for configuration and isolated capture, surveillance/live.py for shared AI
processing, check_camera.py, tests/test_camera.py and this guide. The worker
uses a local OS lock and private process pipes. Native decoder errors are
discarded. The dashboard receives only processed images and display metadata.

Changes to surveillance/dashboard.py and surveillance/dashboard.html add the
local live endpoint and optional preview. surveillance/monitor.py shares its
drawing function. The monitor and surveillance/crops.py direct RTSP inputs
to the private dashboard workflow. README.md links this guide and .gitignore
excludes local settings and footage. Recorder settings and existing model weights are unchanged.


## Training the optional SAP Room phone verifier

The room dashboard loads models/phone_room.npz when available. The webcam
and ordinary evaluation commands keep using models/phone.npz. To revert,
move the room weights out of models and restart the room dashboard.

Keep reviewed desk crops in data/cache/sap_training. Create labels.json in
that directory using the image filenames as keys. For example, a crop with
one keyboard and one phone could have these pixel coordinates in x, y,
width, height order.

~~~json
{"desk.jpg": {"equipment": [[120, 40, 100, 60]], "phone": [[20, 90, 23, 45]]}}
~~~

With the labeled phone archive installed, run the following from the project root.

~~~powershell
.\.runtime\Scripts\python.exe -m tools.train_room_phone
~~~

The script uses reviewed boxes at three scales, horizontal reflections and the
original training partition. Validation selects the blend. Check the held-out
results in reports/phone_room.json. The candidate is saved separately in models/phone_room_candidate.npz. Back up the current room weights before promoting an accepted candidate to models/phone_room.npz and restarting. The scores measure
object proposals on the public dataset. They do not measure sustained use,
grip association or evidence capture. A phone resting on a desk remains a
phone for training purposes. The separate grip checks decide when to save.
Keep local images, labels, reports and room weights out of version control.
