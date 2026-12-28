# Promptable object tracker (OWLv2 + Whisper + CSRT, and YOLO + ByteTrack)

Upload a video, pick one object by **text**, by **drawing a box**, or by **voice**, and the
app follows it through the video, drawing its bounding box over the playing video.

**Track all** mode (new): with your own Ultralytics YOLO model (`.pt`), the app tracks
**every person and vehicle** in the video at once. Each object gets an ID that stays the same
from frame to frame (ByteTrack). Click a box to highlight it and see its path. The panel counts
the objects in the current frame and the unique objects seen so far, per class.

- Boxes come only from **OWLv2** (a discriminative open-vocabulary detector) and the
  **CSRT** tracker. No generative model ever produces coordinates.
- **Whisper** only turns speech into text.
- In Track all mode, boxes come only from **your YOLO model**; **ByteTrack** (or BoT-SORT) only
  links them across frames and assigns the IDs.
- Backend: FastAPI + WebSocket. Frontend: plain HTML/CSS/JS, no build step.

> **Verification status.** This project was built in a sandbox with no GPU and no access to
> Hugging Face, so it has **not yet been run with the real OWLv2 and Whisper weights**.
> Everything else (API, tracking loop with the real CSRT tracker, state machine, UI in a
> real browser, the OWLv2 code path with random weights) was run and tested. See
> `PROGRESS.md` for exactly what was verified and the commands to finish the verification.
> The Track all mode **was** run with real YOLO weights (the public COCO `yolo11n.pt`, standing
> in for your own model) on CPU, through the API, the command-line script and a real browser.

## Setup

Requirements: Python 3.11+ (tested on 3.13), **ffmpeg**, and optionally an NVIDIA GPU.

```bash
# 1. ffmpeg (needed to decode the browser's WebM/Opus voice recordings)
sudo apt install ffmpeg          # Debian/Ubuntu
brew install ffmpeg              # macOS
winget install ffmpeg            # Windows

# 2. Python packages
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. OpenCV fix (needed because ultralytics installs opencv-python, which replaces the
#    OpenCV build that contains the CSRT tracker)
pip uninstall -y opencv-python opencv-python-headless
pip install --force-reinstall --no-deps opencv-contrib-python-headless==5.0.0.93

# 4. Your YOLO model (optional, for the Track all tab)
cp /path/to/best.pt backend/models/

# 5. Run  (or: bash run.sh)
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. API reference: <http://127.0.0.1:8000/docs>.

- **First start** downloads OWLv2 (about 600 MB) from Hugging Face; the first voice request
  downloads Whisper small (about 950 MB). Both are cached afterwards.
- **CUDA.** On Linux, `pip install torch` gives a CUDA build that also runs on CPU. On
  Windows, or for a specific CUDA version, install `torch` and `torchvision` first using the
  command from <https://pytorch.org/get-started/locally/>, then the requirements. The app
  uses the GPU automatically when `torch.cuda.is_available()`; the page header shows the
  device in use. Force one with `TRACKER_DEVICE=cpu` or `TRACKER_DEVICE=cuda:0`.
- **CPU works but is slow**: about 4 s per detection on 2 cores. Playback pauses and shows
  "Processing..." while it waits for results.
- **Microphone** access only works on `http://localhost` / `127.0.0.1` or over HTTPS.
- If ffmpeg is missing, the server logs a warning at startup and the voice route answers
  503 with an explanation; text and box modes still work.
- If `opencv-python` is also installed, uninstall it: only
  `opencv-contrib-python-headless` contains the CSRT tracker (step 3 above; `run.sh` checks this).
- **YOLO model.** Any Ultralytics detection model works (`yolo train` gives you
  `runs/detect/train/weights/best.pt`); segmentation and pose models work too. The first `.pt` in
  `backend/models/` is loaded at startup, or set `TRACKER_YOLO_MODEL=path/to/model.pt`. Without a
  model, or if it fails to load, only the Track all tab is off and it shows the reason. The class
  names come from the model; people and vehicle classes are ticked by default.

## Usage

1. **Choose video** (or drop a file on the player). MP4/H.264 and WebM play in all browsers.
2. Pause on a frame where the object is visible (use `‹` `›` to step frames), then pick the target:
   - **Text**: type an object name ("red car") or a command ("find the red car") and press Find.
   - **Draw box**: drag a tight box around the object.
   - **Voice**: press Record, say "find the red car", press Stop.
   For text and voice you see what was heard, the object names that were extracted, and
   every candidate box with its score. The best one is selected; click another box (or its
   row in the list) to choose it. The **score threshold** slider re-runs the detection.
3. **Start tracking.** The video plays with the box drawn on it. The panel shows the state
   (`tracking` / `lost`), the score, and where the box came from (`tracker`, `detector`, `user`).

**Track all (people and vehicles, YOLO)**

1. Load a video and open the **Track all** tab. Tick the classes to track (people and vehicle
   classes are ticked by default) and set the confidence.
2. Press **Track all**. Tracking starts from the frame on screen. Every object gets a box in
   its own colour with `#ID class score`.
3. Click a box to highlight that object: the others are dimmed and its path over the last
   45 frames is drawn. Click it again, or click empty space, to clear the highlight.
4. The Track panel shows the objects in the current frame and the **unique objects seen so
   far** per class (e.g. "5 person, 1 bus"), which is a count of people and vehicles in the video.

Without the browser: `python scripts/track_all.py video.mp4 --out tracked.mp4 --json tracks.json`
writes an annotated video and every box per frame, and prints the per-class counts and the speed.

## How it works

```
text / voice ──► to_queries ──► OWLv2 text detection ──► candidates ──┐
drawn box ─────────────────────────────────────────────► template ───┤
                                                                      ▼
                         CSRT tracker every frame  ◄──── tracking session (state machine)
                         OWLv2 every N frames (drift correction, re-finding a lost target)
                                                                      │
                               WebSocket: one {frame_index, box, score, state, source} per frame
```

By default (`REDETECT_ENABLED=false`) OWLv2 runs only once, to pick the target; after that
CSRT alone follows it. The state machine below applies when `TRACKER_REDETECT_ENABLED=true`.

- **TRACKING**: CSRT updates every frame. Every `REDETECT_INTERVAL` frames OWLv2 also runs;
  the detection with the highest IoU against the tracker's box is compared with it. If the
  IoU is below `DRIFT_IOU` and the detection is confident, the tracker is re-initialised on
  the detection. After `MAX_MISSES` consecutive checks with no detection, or when CSRT
  reports failure, the state becomes LOST.
- **LOST**: OWLv2 runs every `LOST_REDETECT_INTERVAL` frames; the first detection above the
  threshold (highest score) re-initialises the tracker. While lost, `box` is `null`.
- The prompt (text queries or the template crop) is embedded once per target and reused,
  so each check costs one vision-encoder pass.
- The browser buffers results by frame index and never shows a frame whose result has not
  arrived; it pauses instead.

**Track all mode** is a separate pipeline next to the one above:

```
frame ──► YOLO (.pt) ──► boxes + classes + scores ──► ByteTrack ──► the same boxes with persistent IDs
                                                                     │
             WebSocket /api/ws/track-all/{video_id}: one {frame_index, objects: [{id, box, score, label}]} per frame
```

- YOLO runs on **every** frame (it is fast enough: about 64 ms per 960x720 frame for
  `yolo11n` on 2 CPU cores, far less on a GPU), so there is no separate single-object tracker.
- ByteTrack links each frame's detections to the existing tracks using motion (a Kalman
  filter) and box overlap. It keeps a lost track alive for a short time, so an object that is
  briefly hidden gets its old ID back. Set `TRACKER_YOLO_TRACKER=botsort.yaml` to use BoT-SORT
  (adds camera-motion compensation).
- Every run loads a fresh copy of the model, so its tracker state is new and IDs start at 1.

## Settings

Set as environment variables with the `TRACKER_` prefix (for example
`TRACKER_TEXT_THRESHOLD=0.3`) or in a `.env` file in `backend/`.

**The numeric defaults are starting points, not tuned values.** They were not tuned on real
videos. Use `scripts/evaluate.py` on your own videos to choose them.

| Setting | Default | Meaning |
|---|---|---|
| `DETECTOR_MODEL` | `google/owlv2-base-patch16-ensemble` | OWLv2 checkpoint (id or local folder) |
| `WHISPER_MODEL` | `openai/whisper-small` | Whisper checkpoint |
| `DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `cuda:0` |
| `WHISPER_LANGUAGE` | none (auto-detect) | e.g. `english` |
| `TEXT_THRESHOLD` | 0.2 | minimum score of a text detection |
| `TEMPLATE_REL_THRESHOLD` | 0.9 | template boxes must score at least this fraction of the frame's best score |
| `TEMPLATE_MIN_SCORE` | 0.0 | absolute minimum score of a template box. **At 0 the detector always returns its best match, even when the object is gone**, so a box-mode target can then only become lost when CSRT fails, and it recovers onto whatever matches best. Raise it after looking at the score statistics from `evaluate.py`. |
| `NMS_IOU` | 0.3 | non-maximum-suppression IoU |
| `MAX_CANDIDATES` | 20 | most candidates returned for one prompt |
| `REDETECT_ENABLED` | `false` | `false`: OWLv2 runs once to pick the target, then CSRT alone follows it (fast, but drift is never corrected and a lost target stays lost). `true`: the periodic re-detection described above. |
| `REDETECT_INTERVAL` | 15 | frames between detector checks while tracking |
| `LOST_REDETECT_INTERVAL` | 5 | frames between detector checks while lost |
| `DRIFT_IOU` | 0.5 | tracker/detector IoU below this counts as drift |
| `DRIFT_MIN_SCORE` | 0.3 | text mode: score a detection needs to override a drifted tracker |
| `TEMPLATE_DRIFT_MIN_SCORE` | 0.0 | same for box mode |
| `MAX_MISSES` | 3 | consecutive empty checks before LOST |
| `YOLO_MODEL` | none | path to your YOLO `.pt`; if unset, the first `.pt` in `YOLO_MODEL_DIR` |
| `YOLO_MODEL_DIR` | `models` | folder searched for a `.pt` (relative to `backend/`) |
| `YOLO_CONF` | 0.25 | default confidence for Track all (the slider starts here) |
| `YOLO_IOU` | 0.5 | YOLO non-maximum-suppression IoU |
| `YOLO_IMGSZ` | 640 | YOLO input size; use the size the model was trained at |
| `YOLO_TRACKER` | `bytetrack.yaml` | `bytetrack.yaml`, `botsort.yaml` or your own tracker `.yaml` |
| `YOLO_CLASSES` | none | comma-separated classes ticked by default; none = people and vehicle classes of the model |
| `UPLOAD_DIR` | `uploads` | where uploaded videos are stored (relative to `backend/`) |
| `MAX_UPLOAD_MB` | 2000 | upload size limit; uploads are kept in `UPLOAD_DIR` until you delete them |
| `MIN_BOX_SIZE` | 8 | smallest drawn box, in video pixels |

## Tests and measurement

```bash
cd backend
pytest                                   # 83 tests; no model download needed
TRACKER_TEST_YOLO_MODEL=models/best.pt pytest tests/test_integration_yolo.py   # real YOLO
python scripts/track_all.py video.mp4 --out tracked.mp4 --json tracks.json      # Track all, no browser
python scripts/detect_image.py photo.jpg "red car" --out out.jpg
python scripts/evaluate.py video.mp4 --text "red car"
python scripts/evaluate.py video.mp4 --box 100,80,220,200 --start-frame 30 --gt truth.json
python -m tests.dev_server 8000          # the app with FAKE models, for UI work only
python -m tests.dev_server 8000 0 models/best.pt   # same, but Track all uses your real YOLO
```

- The unit tests cover `postprocess`, `to_queries`, IoU, the session state machine, the HTTP
  and WebSocket API and `evaluate.py`. One integration test runs real OWLv2 text detection
  and is skipped automatically when the weights cannot be loaded.
- Track all: `tests/test_multi_tracking.py` covers the WebSocket protocol, stable IDs, a new ID
  after an object leaves and returns, class filtering, input validation and a missing or broken
  `.pt` (with a fake tracker). `tests/test_integration_yolo.py` runs the real YOLO + ByteTrack on
  a video made from Ultralytics' `bus.jpg` (checks the bus keeps one ID), and the command-line
  script; it is skipped when no `.pt` is available.
- `evaluate.py` reports end-to-end FPS, detector time per call, tracker time per frame,
  detector score statistics and, with a ground-truth file (`{"frame": [x1,y1,x2,y2] | null}`
  JSON or `frame,x1,y1,x2,y2` CSV), mean IoU and the share of frames with IoU above 0.5.

## Layout

```
backend/app/      main.py (routes, WebSockets)  config.py  detector.py  speech.py
                  tracker.py  session.py  video.py  schemas.py  boxes.py
                  multi_tracker.py (YOLO + ByteTrack, Track all mode)
backend/models/   put your YOLO .pt here
backend/scripts/  evaluate.py  detect_image.py  track_all.py
backend/tests/    unit + API tests, fakes, synthetic video generator, dev server
frontend/         index.html  app.js  style.css
```

## Differences from the specification / installed library versions

- transformers 5.22.2: `Owlv2Processor` does not truncate text by default and raises on
  queries longer than 16 tokens, so the detector passes `truncation=True`.
- OpenCV 5.0.0: the CSRT constructor is `cv2.TrackerCSRT_create()` (also `cv2.TrackerCSRT.create()`);
  `cv2.legacy.TrackerCSRT_create()` is kept as a fallback for other builds.
- The detector returns `DetectionResult(detections, best_score)` rather than a bare list.
- Other small decisions are listed in `PROGRESS.md`.

## Known limitations

- **OWLv2 understands object names and simple attributes** ("red car"), not reasoning-style
  commands ("the player who has the ball"). Prompts must be in English.
- **Template (box) detection works best with a tight crop**; a loosely drawn box can lock
  onto the wrong thing. OWLv2 embeds the most object-like region inside the crop.
- **CSRT can drift** under heavy occlusion or fast motion; periodic re-detection reduces
  this but does not remove it. CSRT often does not report failure when an object leaves the
  frame, so going LOST can take up to `MAX_MISSES x REDETECT_INTERVAL` frames (45 by default).
- CSRT gives no confidence; the score shown while tracking is that of the last confirming detection.
- One target at a time, uploaded files only, single user. Videos and targets are kept in
  memory, so they are forgotten when the server restarts (uploaded files stay in `UPLOAD_DIR`).
- Frame indices assume a constant frame rate. With variable-frame-rate videos the box can
  be a frame or two off; re-encode with `ffmpeg -i in.mp4 -r 30 out.mp4`.
- The browser must be able to play the video's codec. The server may accept a file
  (e.g. HEVC or AVI) that the browser cannot play; the UI then asks for MP4/H.264 or WebM.
- Command parsing (`to_queries`) is rule-based and English only.
- **Track all only finds the classes your YOLO model was trained on** (closed vocabulary),
  unlike OWLv2. Its quality is the quality of your model.
- **ID switches** can happen: when two objects cross, or an object is hidden for longer than
  ByteTrack's buffer (30 frames by default), it may come back with a new ID. The "unique
  objects" count is therefore an upper bound on the real number of objects.
- Track all cannot be combined with the single-object modes in one run.

## Image Search (EmbeddingGemma 2 / Gemma 4)

Switch to **Image Search** in the top bar to search across a corpus of images instead of a single video, without affecting any of the existing video tracking modes:

- **Model:** `google/embeddinggemma-2` (Gemma 4 multimodal embedding architecture, Apache 2.0, ungated, 768-d unified vector space for text and images). Install with `pip install -U "sentence-transformers[image]"`.
- **Corpus sources:**
  - Set `TRACKER_IMAGE_DIR=/path/to/images` (e.g. a Google Drive folder on Colab) to index images in place recursively.
  - Set `TRACKER_EXTRA_IMAGE_DIRS=coco=/content/coco/val2017` to attach additional read-only datasets (such as COCO `val2017` unzipped on local Colab SSD) alongside `TRACKER_IMAGE_DIR` without touching existing embeddings.
  - Or upload individual images / an entire folder directly in the browser (stored in `TRACKER_IMAGE_UPLOAD_DIR`, default `backend/image_uploads`).
- **Persistent vector cache & resumable indexing:** Embeddings are saved to `TRACKER_IMAGE_INDEX_DIR` (default `backend/image_index`) and checkpointed every `TRACKER_EMBEDDING_CHECKPOINT_EVERY` images (default `256`), so already-indexed images are reused across restarts and large runs can resume safely.
- **Fast on large corpora:** The gallery shows 24 images at a time ("Load more" for the next ones) and is drawn from the index, not the image folder. Each search match appears as soon as its picture is ready. On a GPU the embedding model is loaded in the background at startup when an index exists (`TRACKER_EMBEDDING_PRELOAD=true/false` forces it on or off).
- **Faster Colab sessions:** `scripts/colab_cache.py` keeps the images on Colab's own disk (unpacked from one zip on Drive) and the downloaded models on Drive; the notebook uses it in steps 2a and 3a. Set `TRACKER_IMAGE_DIR_IGNORE_MTIME=true` when `TRACKER_IMAGE_DIR` is such a copy, so the saved index is reused although the file dates differ.
- **Search in an interval:** Pick a video and a start and end (time or frame numbers) under **Interval** to search only those frames; leave a field empty for "from the beginning" or "to the end". Videos and frame numbers come from file names like `Oturum_1_frame_000123.webp` or `frame_000123_2.webp`. The names hold no time, so times are computed from the frames per second (`TRACKER_IMAGE_FRAME_FPS`, default `7.5`, or the field in the UI). Images that are not frames are left out while an interval is set. Datasets with one folder per video and plain numbers (`bird1/000001.jpg`) work too; set their frame rate with `TRACKER_EXTRA_IMAGE_FPS=uav123=30`.
- **Datasets with their own index:** `TRACKER_EXTRA_INDEX_DIRS=uav123=/path/to/image_index_uav123` (with the same label in `TRACKER_EXTRA_IMAGE_DIRS`) loads a dataset's vectors from a separate folder. The app never removes anything from it, and the main index does not contain it. `Claude outputs/index_uav123_colab.ipynb` creates the one for UAV123.
- **Query modes:** Text query, reference image upload, "Similar" click on any indexed image, or Voice query (using Whisper).
- **CLI pre-indexing (great for Colab):**
  ```bash
  cd backend
  python scripts/index_images.py /path/to/images --extra-dir coco=/content/coco/val2017 --index-dir /path/to/image_index --query "red car"
  ```
