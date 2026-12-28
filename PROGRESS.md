# Progress log

One entry per milestone: what was verified and how.

**Update, December 2026: the app has since been run on Google Colab with the real models.**
See "Verified later on Colab" below. The rest of this log describes the original development checks.

**Environment the original checks ran in:** Linux cloud sandbox, Python 3.13, 2 CPU cores, **no GPU**,
ffmpeg present, and **no network access to huggingface.co**. So the real OWLv2 and Whisper
weights could not be downloaded there, and the milestone checks below were not run with them. To still test as much
real code as possible, three stand-ins were used, and each entry says which one:

- **tiny random OWLv2** (`tests/tiny_owlv2.py`): the real transformers `Owlv2ForObjectDetection`
  architecture and `Owlv2Processor`, small and randomly initialised. Exercises the exact
  library API calls; its boxes are meaningless.
- **full-size random OWLv2**: the real architecture at the real size (155 M parameters, 960x960
  input) with random weights. Gives real compute timings; boxes meaningless.
- **red-blob detector** (`tests/fakes.py`): a colour-threshold detector behind the same
  interface, on a synthetic video (`tests/make_video.py`: a red ball that leaves the frame
  at frame 100 and re-enters at 150). Lets the whole app run end to end with the real CSRT
  tracker, real video decoding, real HTTP/WebSocket and a real browser.

## Verified later on Colab (real weights)

| What | Result |
|---|---|
| OWLv2 (`owlv2-base-patch16-ensemble`) text prompts in the app, Tesla T4 | "red roof", "blue car" and "red car" all returned boxes on 1280x720 frames, 0.65-0.81 s per request |
| CSRT tracking from an OWLv2 box, Tesla T4 | Ran on several targets; one ("red car") was lost after 61 frames, which is final in tracker-only mode |
| Track all with our own `best.pt` (Vehicle, Human) | Tesla T4: 9,022 frames at 48.4 fps. NVIDIA L4: 4,946 frames at 53.1 fps |
| OWLv2 on TNL2K (separate benchmark) | 599 videos: mean IoU 0.369 for text prompts, 0.345 for template images |
| Whisper small + OWLv2 on TNL2K (separate benchmark) | 100 synthetic spoken prompts: mean IoU 0.381 |

## Still to check

| What | Command |
|---|---|
| Real-weights integration test | `pytest tests/test_integration_owlv2.py` |
| A live microphone recording with the real Whisper (so far checked with synthetic speech only) | record in the UI's Voice tab |
| Good threshold values on real videos | `python scripts/evaluate.py video.mp4 --text "..." [--gt truth.json]` |
| "Microphone permission denied" message | deny the permission in a real browser (headless Chromium raised a different error, which was shown correctly) |

## Milestones

1. **Environment and detector.** `pytest`: 12 `postprocess` tests on synthetic tensors
   (non-square landscape and portrait images prove the `max(W, H)` scaling; clamping, NMS,
   relative threshold, `min_score`), 6 IoU/box tests, 6 detector tests on the tiny random
   OWLv2. The detector tests prove the cached-embedding path gives logits identical to
   `model(**inputs)` and `model.image_guided_detection(**inputs)` (max difference 0.0), i.e.
   it is equivalent to the reference code in the spec. `scripts/detect_image.py` was run on
   a generated image with the tiny random OWLv2 saved to disk (loads via `from_pretrained`,
   prints boxes, saves the annotated image). **The check as written (a real detection in a
   sample image) was not possible there; it was done later on Colab.**
2. **Backend skeleton and video.** With the server running: `curl -F file=@ball.mp4
   /api/videos` returned `{fps: 30.0, width: 640, height: 360, frame_count: 240}`;
   `GET /api/videos/{id}` returned the same; a `Range: bytes=100-199` request returned
   `206` with 100 bytes; `/frames/50` returned a JPEG; a text file renamed `.mp4` returned
   415; an out-of-range frame 422; an unknown id 404.
3. **Text mode end to end.** In headless Chromium (Playwright), red-blob detector: uploaded
   the video, stepped to frame 10, typed "find the red ball", saw the parsed query
   "red ball" and one candidate box with score 0.88 drawn on the ball (screenshot checked);
   at threshold 0.95 the UI showed "Nothing detected ... best box scored 0.88".
4. **Mouse mode and first tracking loop.** Same browser session: dragged a box around the
   ball (the server received the box within 2 px of the intended one, which proves the
   display-to-video coordinate mapping), pressed Start, the video played to the end with
   the box on the ball (screenshot at frame 61 checked); 230 results buffered. Real CSRT
   tracker. Mean IoU against the synthetic ground truth over visible frames: 0.74.
5. **Voice mode.** Chromium with a fake microphone device: pressed Record/Stop, the browser
   uploaded real WebM/Opus from `MediaRecorder`, the server decoded it with ffmpeg; with the
   fixed-transcript stand-in for Whisper ("Find the red ball.") the candidates were
   identical to typing it. `pytest`: WebM/Opus decodes to 16 kHz mono; garbage audio gives
   400; missing ffmpeg gives 503 with an install hint. **Whisper itself was not run here** (it was
   run later in the TNL2K benchmark).
6. **Re-detection.** `pytest tests/test_session.py`: 11 state-machine tests with a fake
   detector and fake tracker (drift correction, highest-IoU choice, miss counter, LOST after
   `MAX_MISSES`, LOST on tracker failure, recovery with highest score, lost-interval timing).
   End to end (real CSRT, red-blob detector, both text and box targets): tracking until the
   ball leaves, `lost` with `box: null`, recovered by the detector when it re-enters, then
   drift-corrected from the partial box to the full ball. Seen in the browser too
   (state chip "lost" at frame 126, "tracking" again at frame 201).
7. **Integration and performance.** All three modes ran in one browser session.
   `scripts/evaluate.py` is covered by `tests/test_evaluate.py` (red-blob detector).
   Profiling with the full-size random OWLv2 on 2 CPU cores, 1280x720 frame: detection
   4.1 s per call, CSRT 25 ms per frame, so with `REDETECT_INTERVAL=15` about 3.4 fps and
   the detector is 92% of the time. Detection dominates, so the query embedding is cached
   per target (built in from the start): this saves a second full vision pass (4.3 s, +105%)
   on every template call, and 26 ms (0.6%) on every text call. With a slow detector
   (1 s per call) the browser paused playback, showed "Processing...", and resumed when
   results arrived; it never showed a frame whose result had not arrived.
8. **Polish and docs.** `pytest`: every route has a description in the OpenAPI schema.
   Checked in the browser: messages for nothing detected, unsupported video, lost
   connection, no microphone, command-words-only text; phone-width layout (390 px) has no
   horizontal overflow; no console errors in any run. Full suite: 72 passed, 1 skipped
   (the real-weights integration test).

## Later changes (requested by the project owner)

- **Terminal logging.** The server logs every target request (frame, queries, boxes, scores,
  time), every detector call during tracking, state changes, a progress line every 5 s and
  a summary. Checked by reading the terminal output of runs with the red-blob detector.
- **Tracker-only mode is now the default** (`REDETECT_ENABLED=false`): OWLv2 runs once to
  pick the target, then CSRT alone follows it. Periodic re-detection (milestone 6) is still
  there behind `TRACKER_REDETECT_ENABLED=true`. Verified by `pytest` (74 passed, 1 skipped):
  the detector is called exactly once for a whole tracked video, and LOST is final.

- **Track all mode: multi-object tracking with a custom YOLO model** (YOLO `.pt` + ByteTrack).
  New: `app/multi_tracker.py`, the `/api/ws/track-all/{video_id}` WebSocket, YOLO fields in
  `/api/settings`, the "Track all" tab, `scripts/track_all.py`. The two existing WebSockets
  now share one start/stop control loop (behaviour unchanged; all earlier tests pass).
  Verified with **real weights** (public COCO `yolo11n.pt`, ultralytics 8.4.231, CPU, 2 cores):
  - `pytest`: 85 passed, 1 skipped (the OWLv2 weights test) with `TRACKER_TEST_YOLO_MODEL` set;
    83 passed, 3 skipped without a `.pt`. The real-weights test tracks a pan over `bus.jpg`:
    the bus keeps one ID on every frame, 4-5 person IDs in total.
  - Headless Chromium against the real YOLO: uploaded a 960x720 WebM, Track all, playback with
    one coloured box and ID per person and the bus, clicked a person (highlighted, path drawn,
    the others dimmed), per-class counts shown ("1 bus, 5 person" unique). Phone width (390 px):
    no horizontal overflow. No console errors.
  - `scripts/track_all.py` on the same video: 90 frames, 64 ms per frame for YOLO + ByteTrack,
    13.5 fps end to end including decoding and writing the annotated video; "1 bus, 5 person".
  - Found and fixed in setup: `pip install ultralytics` installs `opencv-python`, which
    **removes CSRT** (checked: `TrackerCSRT` missing afterwards). README step 3 restores it;
    `run.sh` refuses to start with a clear fix if CSRT is missing.
  - Small fixes found while doing this: choosing a new target, or uploading a new video, now
    clears the previous run's boxes (before, old tracking boxes could hide the new candidates).
  - Our own `.pt` and GPU runs were done later on Colab (see above). To repeat them, run
    `TRACKER_TEST_YOLO_MODEL=models/best.pt pytest tests/test_integration_yolo.py` and
    `python scripts/track_all.py your_video.mp4 --out tracked.mp4` with it.

## Decisions

- **Detector API.** `detect_text` / `detect_template` return a `DetectionResult`
  (`detections` sorted by score, plus `best_score`) instead of a bare list, because the API
  must report the best score when nothing passes the threshold. Internally both go through
  `embed_text` / `embed_template` + `detect(frame, query)` so the embedding is reused per target.
- **Text queries are truncated** to the text encoder's 16 tokens. Without `truncation=True`
  the installed processor raises on a long query.
- **CSRT has no confidence.** The `score` in tracker frames is the score of the last
  detection that confirmed the target (null for a drawn box until the first confirmation).
- **`from_frame` other than the target's frame**: the box is only known on the frame the
  target was picked on, so tracking from any other frame starts in LOST with an immediate
  detection. The UI always starts from the target's frame.
- **"Confident" in drift correction** is a named setting: `DRIFT_MIN_SCORE` (text) and
  `TEMPLATE_DRIFT_MIN_SCORE` (template; scores have a different scale).
- **Extra routes** beyond the spec: `GET /api/videos/{id}` (metadata), `GET
  /api/videos/{id}/frames/{n}` (JPEG, to check frame alignment), `GET /api/settings` (UI
  defaults). The WebSocket `start` message accepts an optional `threshold`.
- **Extra modules**: `app/boxes.py` (IoU and clamping, used by four modules),
  `scripts/detect_image.py` (milestone 1 check).
- **Threshold slider** re-runs the last text/voice prompt on the same frame; it has no
  effect on a drawn box. A voice prompt re-run this way is sent as text.
- **Custom playback controls** instead of native ones, because the canvas overlay covers
  the video and frame-accurate stepping is needed to pick a frame.
- **Settings use the `TRACKER_` env prefix** to avoid collisions with common names like `DEVICE`.
- **Python**: built and tested on 3.13; nothing newer than 3.10 syntax is used.
- **Track all: a fresh model per run.** Ultralytics stores the tracker inside the model's
  predictor, and `persist=True` keeps it across calls. Loading the `.pt` again for each run
  (well under a second) is the simplest reliable way to reset IDs and to keep two runs apart.
- **Track all: YOLO on every frame, no CSRT.** YOLO is fast enough per frame, and the
  tracker needs a detection on every frame to keep IDs; CSRT would add nothing.
- **Track all starts from the frame on screen** (from 0 if the video is at its end); there is
  no target frame in this mode.

## Performance pass

Measured on 2 CPU cores, no GPU (`pytest`: 97 passed, 2 skipped, including 6 new tests in
`tests/test_optimizations.py`).

- **Frames are decoded ahead on their own thread** (`video.PrefetchReader`) in both tracking
  WebSockets and in `scripts/track_all.py`, so decoding overlaps with CSRT / YOLO. 1080p H.264,
  300 frames, real CSRT through the API: 18.3 -> 20.4 fps. Track all with a 60 ms/frame model:
  14.8 -> 16.4 fps (now limited by the model alone). The gain is the decode time per frame, so it
  is larger for high-bitrate or 4K camera footage.
- **OWLv2 vision output is cached for the last 2 frames** (keyed by pixel content) and text
  prompts are embedded once. Re-detecting on the same frame (threshold slider, another object
  name) took 4.5 s per call with the full-size model on CPU; now 0.01-0.04 s. Results are identical.
- **Decoded frames are cached** (last 4) for target picking and `/frames`, so repeated requests on
  a paused frame skip the seek + decode.
- **Uploads are stored by content hash**: uploading the same video again reuses the file on disk
  instead of adding another copy.
- **YOLO runs in FP16 on NVIDIA GPUs** (`half=True`); CPU and MPS unchanged.
- **Image Search**: thumbnails decode JPEGs at reduced scale, are cached in memory and by the
  browser (URL carries the file's mtime); top-k ranking uses a partial sort.
