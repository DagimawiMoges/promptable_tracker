"use strict";
/* Promptable object tracker frontend. No framework, no build step.
 *
 * Coordinates: every box from/to the API is [x1, y1, x2, y2] in ORIGINAL video pixels.
 * pictureRect() is the single place that knows how the picture is scaled on screen;
 * the canvas context is transformed so all drawing code works in video pixels.
 */

const $ = (id) => document.getElementById(id);
const els = {
  stage: $("stage"), placeholder: $("placeholder"), video: $("video"), canvas: $("overlay"),
  busy: $("busy"), busyText: $("busy-text"), transport: $("transport"),
  play: $("play"), prev: $("prev"), next: $("next"), seek: $("seek"), frameLabel: $("frame-label"),
  file: $("file"), videoInfo: $("video-info"), env: $("env"),
  library: $("library"), libraryRow: $("library-row"),
  targetCard: $("target-card"), trackCard: $("track-card"),
  textForm: $("tab-text"), text: $("text"), record: $("record"), recordInfo: $("record-info"),
  threshold: $("threshold"), thresholdValue: $("threshold-value"), thresholdRow: $("threshold-row"),
  facts: $("facts"), transcript: $("transcript"), transcriptLabel: $("transcript-label"), queries: $("queries"),
  candidates: $("candidates"), start: $("start"), stop: $("stop"),
  state: $("state"), score: $("score"), source: $("source"), processed: $("processed"),
  message: $("message"), messageText: $("message-text"), messageClose: $("message-close"),
  targetDetails: $("target-details"), scoreRow: $("score-row"), sourceRow: $("source-row"),
  yoloInfo: $("yolo-info"), yoloModel: $("yolo-model"), yoloClasses: $("yolo-classes"),
  yoloClassList: $("yolo-class-list"), yoloAll: $("yolo-all"), yoloNone: $("yolo-none"),
  yoloConf: $("yolo-conf"), yoloConfValue: $("yolo-conf-value"), yoloConfRow: $("yolo-conf-row"),
  multiStats: $("multi-stats"), inFrame: $("in-frame"), unique: $("unique"), focus: $("focus"),
};
const ctx = els.canvas.getContext("2d");

const COLORS = { tracked: "#46d483", candidate: "#4cc2ff", selected: "#ffd84c", lost: "#ffb347", drawing: "#ffffff" };
const MAX_RECORD_MS = 10000;
const TRAIL_FRAMES = 45; // how far back the highlighted object's path is drawn (Track all mode)

const state = {
  settings: null,       // GET /api/settings
  video: null,          // {video_id, fps, width, height, frame_count}
  frame: 0,             // frame currently shown
  tab: "text",
  target: null,         // last TargetOut
  lastText: null,       // text of the last text/voice prompt (to re-run when the threshold changes)
  drag: null,           // {x0, y0, x1, y1} in video pixels while drawing a box
  requests: 0,          // running HTTP requests (busy indicator)
  // tracking
  ws: null,
  results: new Map(),   // frame_index -> {box, score, state, source}
  tracking: false,      // stream open and not finished
  startFrame: 0,
  lastReceived: -1,
  streamDone: false,
  waiting: false,       // playback paused by us until results arrive
  recorder: null,
  // "Track all" (YOLO multi-object) mode
  streamKind: null,     // "single" (one target, OWLv2 + CSRT) | "multi" (YOLO + ByteTrack) | null
  focusId: null,        // highlighted track ID
  unique: new Map(),    // label -> Set of track IDs seen so far
};

/* ---------- messages ---------- */

function notify(text, kind = "info") {
  els.messageText.textContent = text;
  els.message.dataset.kind = kind;
  els.message.hidden = false;
}
function clearMessage() { els.message.hidden = true; }
els.messageClose.addEventListener("click", clearMessage);

function refreshBusy() {
  const text = state.waiting ? "Processing… waiting for tracking results"
    : state.requests > 0 ? "Working…" : "";
  els.busy.hidden = !text;
  els.busyText.textContent = text;
}

/* ---------- API ---------- */

async function api(path, options = {}) {
  state.requests++; refreshBusy();
  try {
    let response;
    try {
      response = await fetch(path, options);
    } catch {
      throw new Error("Cannot reach the server. Is it still running?");
    }
    const isJson = (response.headers.get("content-type") || "").includes("json");
    const body = isJson ? await response.json() : null;
    if (!response.ok) {
      let detail = body && body.detail;
      if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
      throw new Error(detail || `Request failed (${response.status})`);
    }
    return body;
  } finally {
    state.requests--; refreshBusy();
  }
}
const postJson = (path, data) =>
  api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

/* ---------- geometry: the one helper that maps video pixels <-> screen ---------- */

function pictureRect() {
  // Where the picture is drawn inside the stage (CSS px) and how many CSS px one video px takes.
  const v = els.video, meta = state.video;
  const box = v.getBoundingClientRect(), stage = els.stage.getBoundingClientRect();
  const scale = Math.min(box.width / meta.width, box.height / meta.height); // object-fit: contain
  const width = meta.width * scale, height = meta.height * scale;
  return {
    left: box.left - stage.left + (box.width - width) / 2,
    top: box.top - stage.top + (box.height - height) / 2,
    width, height, scale,
  };
}

function syncCanvas() {
  if (!state.video) return;
  const r = pictureRect(), dpr = window.devicePixelRatio || 1;
  Object.assign(els.canvas.style, { left: `${r.left}px`, top: `${r.top}px`, width: `${r.width}px`, height: `${r.height}px` });
  els.canvas.width = Math.max(1, Math.round(r.width * dpr));
  els.canvas.height = Math.max(1, Math.round(r.height * dpr));
  draw();
}

function eventToVideoPoint(event) {
  const rect = els.canvas.getBoundingClientRect(), meta = state.video;
  const x = ((event.clientX - rect.left) / rect.width) * meta.width;
  const y = ((event.clientY - rect.top) / rect.height) * meta.height;
  return { x: Math.min(Math.max(x, 0), meta.width), y: Math.min(Math.max(y, 0), meta.height) };
}

/* ---------- drawing ---------- */

function drawBox(box, color, label, { dashed = false, k, width = 2.5 }) {
  const [x1, y1, x2, y2] = box;
  ctx.lineWidth = width / k;
  ctx.strokeStyle = color;
  ctx.setLineDash(dashed ? [8 / k, 6 / k] : []);
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  ctx.setLineDash([]);
  if (!label) return;
  const size = 13 / k, pad = 4 / k;
  ctx.font = `600 ${size}px system-ui, sans-serif`;
  const w = ctx.measureText(label).width + pad * 2, h = size + pad * 2;
  const ly = y1 - h >= 0 ? y1 - h : y1; // above the box, or inside when at the top edge
  const lx = Math.min(x1, state.video.width - w);
  ctx.fillStyle = color;
  ctx.fillRect(lx, ly, w, h);
  ctx.fillStyle = "#0b0e11";
  ctx.textBaseline = "top";
  ctx.fillText(label, lx + pad, ly + pad);
}

function drawBadge(text, color, k) {
  const size = 14 / k, pad = 6 / k, margin = 12 / k;
  ctx.font = `600 ${size}px system-ui, sans-serif`;
  const w = ctx.measureText(text).width + pad * 2, h = size + pad * 2;
  ctx.fillStyle = color;
  ctx.fillRect(state.video.width - w - margin, margin, w, h);
  ctx.fillStyle = "#0b0e11";
  ctx.textBaseline = "top";
  ctx.fillText(text, state.video.width - w - margin + pad, margin + pad);
}

/* Track all mode: a distinct, stable colour per track ID (golden-angle hue steps). */
const colorForId = (id) => `hsl(${(id * 137.508) % 360} 85% 62%)`;

function drawObjects(objects, k) {
  const focused = state.focusId;
  if (focused != null) drawTrail(focused, k);
  // highlighted object last, so it is on top
  const ordered = [...objects].sort((a, b) => (a.id === focused) - (b.id === focused));
  for (const o of ordered) {
    const dim = focused != null && o.id !== focused;
    ctx.globalAlpha = dim ? 0.45 : 1;
    const label = `#${o.id} ${o.label} ${o.score.toFixed(2)}`;
    drawBox(o.box, colorForId(o.id), dim ? `#${o.id}` : label, { k, width: o.id === focused ? 4.5 : 2.5 });
  }
  ctx.globalAlpha = 1;
}

function drawTrail(id, k) {
  // path of the highlighted object's box centre over the last TRAIL_FRAMES frames
  const points = [];
  for (let f = Math.max(state.startFrame, state.frame - TRAIL_FRAMES); f <= state.frame; f++) {
    const r = state.results.get(f);
    const o = r && r.objects && r.objects.find((x) => x.id === id);
    if (o) points.push([(o.box[0] + o.box[2]) / 2, (o.box[1] + o.box[3]) / 2]);
  }
  if (points.length < 2) return;
  ctx.strokeStyle = colorForId(id);
  ctx.lineWidth = 2.5 / k;
  ctx.setLineDash([]);
  ctx.beginPath();
  points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.stroke();
}

function draw() {
  if (!state.video) return;
  const k = els.canvas.width / state.video.width; // device px per video px
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, els.canvas.width, els.canvas.height);
  ctx.setTransform(k, 0, 0, k, 0, 0);

  const result = state.results.get(state.frame);
  if (result && result.objects) {
    drawObjects(result.objects, k);
  } else if (result) {
    if (result.box) {
      const label = result.score == null ? "tracking" : `tracking ${result.score.toFixed(2)}`;
      drawBox(result.box, COLORS.tracked, label, { k });
    } else {
      const searching = !state.settings || state.settings.redetect_enabled;
      drawBadge(searching ? "target lost: searching…" : "target lost", COLORS.lost, k);
    }
  } else if (state.target && state.results.size === 0 && state.frame === state.target.frame_index) {
    state.target.candidates.forEach((c, i) => {
      const selected = i === state.target.selected_index;
      const label = state.target.mode === "box" ? "your box" : `${c.label} ${c.score.toFixed(2)}`;
      drawBox(c.box, selected ? COLORS.selected : COLORS.candidate, label, { dashed: !selected, k });
    });
  }
  if (state.drag) {
    const d = state.drag;
    drawBox([Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.max(d.x0, d.x1), Math.max(d.y0, d.y1)],
      COLORS.drawing, null, { dashed: true, k });
  }
  updateStatus(result);
}

function updateStatus(result) {
  const multi = state.streamKind === "multi";
  els.scoreRow.hidden = els.sourceRow.hidden = multi;
  els.multiStats.hidden = !multi;
  if (multi) updateMultiStats(result);
  let label = "idle";
  if (state.waiting) label = "processing";
  else if (result) label = result.state || "tracking";
  els.state.textContent = label;
  els.state.dataset.state = label;
  els.score.textContent = result && result.score != null ? result.score.toFixed(2) : "–";
  els.source.textContent = (result && result.source) || "–";
  if (state.results.size && state.video) {
    const done = state.streamDone ? " (done)" : "";
    els.processed.textContent = `frames ${state.startFrame}–${state.lastReceived}${done}`;
  } else {
    els.processed.textContent = "–";
  }
}

const countText = (counts) => {
  const parts = [...counts].sort(([a], [b]) => a.localeCompare(b)).map(([label, n]) => `${n} ${label}`);
  return parts.length ? parts.join(", ") : "none";
};

function updateMultiStats(result) {
  const inFrame = new Map();
  if (result && result.objects) result.objects.forEach((o) => inFrame.set(o.label, (inFrame.get(o.label) || 0) + 1));
  els.inFrame.textContent = result ? countText(inFrame) : "–";
  els.unique.textContent = countText(new Map([...state.unique].map(([label, ids]) => [label, ids.size])));
  if (state.focusId == null) {
    els.focus.textContent = state.results.size ? "click a box to highlight it" : "–";
  } else {
    const o = result && result.objects && result.objects.find((x) => x.id === state.focusId);
    els.focus.textContent = o ? `#${o.id} ${o.label} · score ${o.score.toFixed(2)}` : `#${state.focusId} (not in this frame)`;
  }
}

/* ---------- video + frame clock ---------- */

const frameTime = (index) => (index + 0.5) / state.video.fps; // middle of the frame: robust to rounding
const lastFrame = () => state.video.frame_count - 1;

function seekToFrame(index) {
  index = Math.min(Math.max(index, 0), lastFrame());
  els.video.currentTime = frameTime(index);
  if (!("requestVideoFrameCallback" in HTMLVideoElement.prototype)) onFrame(index);
}

function onFrame(index) {
  state.frame = Math.min(Math.max(index, 0), lastFrame());
  els.seek.value = String(state.frame);
  els.frameLabel.textContent = `${state.frame} / ${lastFrame()}`;
  // Results for this frame have not arrived yet: hold playback until they do.
  if (state.tracking && !els.video.paused && state.frame >= state.startFrame && !state.results.has(state.frame)) {
    state.waiting = true;
    els.video.pause();
    refreshBusy();
  }
  draw();
}

function startFrameClock() {
  const v = els.video;
  if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
    const tick = (_now, meta) => {
      if (state.video) onFrame(Math.round(meta.mediaTime * state.video.fps));
      v.requestVideoFrameCallback(tick);
    };
    v.requestVideoFrameCallback(tick);
  } else {
    let shown = -1;
    const tick = () => {
      if (state.video) {
        const index = Math.floor(v.currentTime * state.video.fps + 1e-3);
        if (index !== shown) { shown = index; onFrame(index); }
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
}

function maybeResume() {
  if (!state.waiting) return;
  const buffer = Math.round(state.video.fps); // ~1 s of results before resuming, to avoid stutter
  const enough = state.streamDone || !state.tracking || state.lastReceived >= Math.min(state.frame + buffer, lastFrame());
  if (enough && state.results.has(state.frame)) {
    state.waiting = false;
    refreshBusy();
    els.video.play().catch(() => {});
  } else if (!state.tracking) {
    state.waiting = false;
    refreshBusy();
  }
}

els.play.addEventListener("click", () => {
  if (els.video.paused && !state.waiting) els.video.play().catch(() => {});
  else { state.waiting = false; refreshBusy(); els.video.pause(); }
});
els.prev.addEventListener("click", () => { els.video.pause(); seekToFrame(state.frame - 1); });
els.next.addEventListener("click", () => { els.video.pause(); seekToFrame(state.frame + 1); });
els.seek.addEventListener("input", () => { state.waiting = false; refreshBusy(); els.video.pause(); seekToFrame(Number(els.seek.value)); });
els.video.addEventListener("play", () => { els.play.textContent = "❚❚"; els.play.setAttribute("aria-label", "Pause"); });
els.video.addEventListener("pause", () => {
  if (state.waiting) return; // paused by us, playback will resume
  els.play.textContent = "▶"; els.play.setAttribute("aria-label", "Play");
});
els.video.addEventListener("error", () => {
  if (!state.video) return;
  notify("Your browser cannot play this video format (the server could read it). " +
    "Convert it to MP4 (H.264) or WebM and upload again.", "error");
});
els.video.addEventListener("loadeddata", syncCanvas);
new ResizeObserver(syncCanvas).observe(els.video);
window.addEventListener("resize", syncCanvas);

/* ---------- upload ---------- */

async function uploadVideo(file) {
  if (!file) return;
  clearMessage();
  stopTracking();
  if (state.settings && file.size > state.settings.max_upload_mb * 1024 * 1024) {
    notify(`The file is larger than the ${state.settings.max_upload_mb} MB upload limit.`, "error");
    return;
  }
  els.videoInfo.textContent = "Uploading…";
  const form = new FormData();
  form.append("file", file);
  let meta;
  try {
    meta = await api("/api/videos", { method: "POST", body: form });
  } catch (error) {
    els.videoInfo.textContent = state.video ? describeVideo(state.video) : "No video loaded";
    notify(error.message, "error");
    return;
  }
  showVideo(meta, file.name);
}

/* Open a video that already lives on the server (VIDEO_DIR, e.g. Google Drive on Colab): no upload. */
async function openLibraryVideo(name) {
  if (!name) return;
  clearMessage();
  stopTracking();
  els.videoInfo.textContent = "Opening…";
  let meta;
  try {
    meta = await postJson("/api/library/open", { name });
  } catch (error) {
    els.videoInfo.textContent = state.video ? describeVideo(state.video) : "No video loaded";
    notify(error.message, "error");
    return;
  }
  showVideo(meta, name);
}

async function loadLibrary() {
  const items = await api("/api/library");
  for (const item of items) {
    const option = document.createElement("option");
    option.value = item.name;
    option.textContent = `${item.name} (${item.size_mb} MB)`;
    els.library.append(option);
  }
  if (!items.length) els.library.options[0].textContent = "No videos in the server's video folder";
  els.libraryRow.hidden = false;
}

function showVideo(meta, name) {
  state.video = meta;
  state.frame = 0;
  clearResults();
  setTarget(null);
  els.videoInfo.textContent = describeVideo(meta, name);
  els.seek.max = String(meta.frame_count - 1);
  els.placeholder.hidden = true;
  els.video.hidden = false;
  els.canvas.hidden = false;
  els.transport.hidden = false;
  els.targetCard.setAttribute("aria-disabled", "false");
  els.video.src = `/api/videos/${meta.video_id}/file`;
  els.video.load();
  onFrame(0);
}
const describeVideo = (m, name) =>
  `${name ? name + " · " : ""}${m.width}×${m.height} · ${m.fps.toFixed(2)} fps · ${m.frame_count} frames`;

els.file.addEventListener("change", () => { uploadVideo(els.file.files[0]); els.file.value = ""; });
els.library.addEventListener("change", () => { openLibraryVideo(els.library.value); els.library.value = ""; });
els.stage.addEventListener("dragover", (e) => { e.preventDefault(); els.stage.classList.add("dragover"); });
els.stage.addEventListener("dragleave", () => els.stage.classList.remove("dragover"));
els.stage.addEventListener("drop", (e) => {
  e.preventDefault();
  els.stage.classList.remove("dragover");
  uploadVideo(e.dataTransfer.files[0]);
});

/* ---------- target selection ---------- */

function setTarget(target) {
  state.target = target;
  if (!target) state.lastText = null;
  refreshStart();

  els.facts.hidden = !target || target.mode === "box";
  if (target && target.mode !== "box") {
    const showTranscript = target.transcript != null;
    els.transcript.hidden = els.transcriptLabel.hidden = !showTranscript;
    els.transcript.textContent = showTranscript ? `“${target.transcript}”` : "";
    els.queries.textContent = target.queries && target.queries.length ? target.queries.join(", ") : "(no object name recognised)";
  }

  els.candidates.replaceChildren();
  if (target && target.mode !== "box") {
    target.candidates.forEach((c, i) => {
      const li = document.createElement("li"), button = document.createElement("button");
      const name = document.createElement("span"), score = document.createElement("span");
      button.type = "button";
      button.setAttribute("aria-pressed", String(i === target.selected_index));
      name.textContent = `${i + 1}. ${c.label}`;
      score.className = "score";
      score.textContent = c.score.toFixed(2);
      button.append(name, score);
      button.addEventListener("click", () => selectCandidate(i));
      li.append(button);
      els.candidates.append(li);
    });
  }
  updateCanvasMode();
  draw();
}

function reportTarget(target) {
  if (target.mode === "box") {
    notify("Box set. Press “Start tracking”.");
  } else if (!target.queries || !target.queries.length) {
    notify(`No object name recognised${target.transcript != null ? ` in “${target.transcript}”` : ""}. ` +
      "Try something like “find the red car”.", "warn");
  } else if (!target.candidates.length) {
    const best = target.best_score != null ? ` The best box scored ${target.best_score.toFixed(2)}` +
      ` (threshold ${target.threshold.toFixed(2)}); lower the threshold to see weaker matches.` : "";
    notify(`Nothing detected for “${target.queries.join(", ")}” on this frame.${best}`, "warn");
  } else {
    const n = target.candidates.length;
    notify(`${n} candidate${n > 1 ? "s" : ""} found. The best one is selected; click another box to change it, then start tracking.`);
  }
}

async function newTarget(request) {
  if (!state.video) return;
  stopTracking();
  clearResults(); // a new target: show its candidates, not the previous run's boxes
  els.video.pause();
  clearMessage();
  try {
    const target = await request();
    seekIfNeeded(target.frame_index);
    setTarget(target);
    reportTarget(target);
  } catch (error) {
    notify(error.message, "error");
  }
}
function seekIfNeeded(index) { if (state.frame !== index) seekToFrame(index); }

function findByText(text) {
  state.lastText = text;
  return newTarget(() => postJson(`/api/videos/${state.video.video_id}/targets/text`, {
    frame_index: state.frame, text, threshold: Number(els.threshold.value),
  }));
}

els.textForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = els.text.value.trim();
  if (!text) { notify("Type an object name first, e.g. “red car”.", "warn"); return; }
  findByText(text);
});

async function selectCandidate(index) {
  if (!state.target || state.tracking) return;
  try {
    const out = await postJson(`/api/targets/${state.target.target_id}/select`, { candidate_index: index });
    setTarget({ ...state.target, selected_index: out.selected_index });
  } catch (error) {
    notify(error.message, "error");
  }
}

els.threshold.addEventListener("input", () => { els.thresholdValue.textContent = Number(els.threshold.value).toFixed(2); });
els.threshold.addEventListener("change", () => {
  // Re-run the last text/voice prompt with the new threshold (only before tracking has started).
  if (state.lastText && state.target && state.target.mode !== "box" && !state.tracking && state.results.size === 0) {
    const frame = state.target.frame_index;
    seekIfNeeded(frame);
    state.frame = frame;
    findByText(state.lastText);
  }
});

/* tabs */
document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
  state.tab = tab.dataset.tab;
  document.querySelectorAll(".tab").forEach((t) => {
    const active = t === tab;
    t.classList.toggle("active", active);
    t.setAttribute("aria-selected", String(active));
    $(`tab-${t.dataset.tab}`).hidden = !active;
  });
  els.thresholdRow.hidden = state.tab === "box" || state.tab === "yolo";
  els.targetDetails.hidden = state.tab === "yolo";
  if (state.tab === "box") els.video.pause();
  refreshStart();
  updateCanvasMode();
}));

/* ---------- Track all (YOLO + ByteTrack) ---------- */

const selectedClasses = () => [...els.yoloClassList.querySelectorAll("input:checked")].map((i) => i.value);

function setupYolo(s) {
  if (!s.yolo_available) {
    els.yoloInfo.textContent = s.yolo_error || "No YOLO model is loaded on the server.";
    els.yoloInfo.dataset.kind = "warn";
    els.yoloClasses.hidden = els.yoloConfRow.hidden = true;
    return;
  }
  els.yoloModel.textContent = `Model: ${s.yolo_model} · tracker: ${s.yolo_tracker.replace(/\.ya?ml$/, "")}`;
  els.yoloConf.value = String(s.yolo_conf);
  els.yoloConfValue.textContent = s.yolo_conf.toFixed(2);
  const ticked = new Set(s.yolo_default_classes);
  els.yoloClassList.replaceChildren(...s.yolo_classes.map((name) => {
    const label = document.createElement("label"), box = document.createElement("input"), text = document.createElement("span");
    box.type = "checkbox";
    box.value = name;
    box.checked = ticked.has(name);
    box.addEventListener("change", refreshStart);
    text.textContent = name;
    label.append(box, text);
    return label;
  }));
}

function tickAll(checked) {
  els.yoloClassList.querySelectorAll("input").forEach((i) => { i.checked = checked; });
  refreshStart();
}
els.yoloAll.addEventListener("click", () => tickAll(true));
els.yoloNone.addEventListener("click", () => tickAll(false));
els.yoloConf.addEventListener("input", () => { els.yoloConfValue.textContent = Number(els.yoloConf.value).toFixed(2); });

function canStart() {
  if (state.tracking || !state.video) return false;
  if (state.tab === "yolo") return !!(state.settings && state.settings.yolo_available) && selectedClasses().length > 0;
  return !!state.target && state.target.selected_index != null;
}

function refreshStart() {
  const ok = canStart();
  els.start.disabled = !ok;
  els.start.textContent = state.tab === "yolo" ? "Track all" : "Start tracking";
  const active = ok || state.tracking || state.results.size > 0;
  els.trackCard.setAttribute("aria-disabled", active ? "false" : "true");
}

function clearResults() {
  state.results.clear();
  state.unique = new Map();
  state.focusId = null;
  state.streamKind = null;
  state.lastReceived = -1;
  state.streamDone = false;
}

function updateCanvasMode() {
  const drawMode = state.tab === "box" && !state.tracking;
  els.canvas.classList.toggle("draw", drawMode);
  const pickCandidate = !!state.target && state.target.candidates.length > 1 && state.results.size === 0;
  const pickObject = state.streamKind === "multi" && state.results.size > 0;
  els.canvas.classList.toggle("pick", !drawMode && (pickCandidate || pickObject));
}

/* canvas pointer input: draw a box (Draw tab) or click a candidate. Pointer events cover mouse and touch. */
els.canvas.addEventListener("pointerdown", (event) => {
  if (!state.video) return;
  const current = state.results.get(state.frame);
  if (current && current.objects && state.tab !== "box") { // Track all: click a box to highlight that ID
    const p = eventToVideoPoint(event);
    let hit = null, hitArea = Infinity;
    current.objects.forEach((o) => {
      const [x1, y1, x2, y2] = o.box, area = (x2 - x1) * (y2 - y1);
      if (p.x >= x1 && p.x <= x2 && p.y >= y1 && p.y <= y2 && area < hitArea) { hit = o; hitArea = area; }
    });
    state.focusId = hit && hit.id !== state.focusId ? hit.id : null;
    draw();
    return;
  }
  if (state.tracking) return;
  const p = eventToVideoPoint(event);
  if (state.tab === "box") {
    els.video.pause();
    els.canvas.setPointerCapture(event.pointerId);
    state.drag = { x0: p.x, y0: p.y, x1: p.x, y1: p.y };
    event.preventDefault();
    return;
  }
  const t = state.target;
  if (!t || state.results.size || state.frame !== t.frame_index) return;
  let hit = -1, hitArea = Infinity; // smallest candidate under the pointer wins
  t.candidates.forEach((c, i) => {
    const [x1, y1, x2, y2] = c.box, area = (x2 - x1) * (y2 - y1);
    if (p.x >= x1 && p.x <= x2 && p.y >= y1 && p.y <= y2 && area < hitArea) { hit = i; hitArea = area; }
  });
  if (hit >= 0 && hit !== t.selected_index) selectCandidate(hit);
});
els.canvas.addEventListener("pointermove", (event) => {
  if (!state.drag) return;
  const p = eventToVideoPoint(event);
  state.drag.x1 = p.x; state.drag.y1 = p.y;
  draw();
});
function endDrag(event, commit) {
  if (!state.drag) return;
  const d = state.drag;
  state.drag = null;
  if (els.canvas.hasPointerCapture(event.pointerId)) els.canvas.releasePointerCapture(event.pointerId);
  const box = [Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.max(d.x0, d.x1), Math.max(d.y0, d.y1)].map(Math.round);
  const min = state.settings ? state.settings.min_box_size : 8;
  if (!commit || box[2] - box[0] < min || box[3] - box[1] < min) {
    draw();
    if (commit) notify(`That box is too small. Drag a box of at least ${min}×${min} video pixels around the object.`, "warn");
    return;
  }
  newTarget(() => postJson(`/api/videos/${state.video.video_id}/targets/box`, { frame_index: state.frame, box }));
}
els.canvas.addEventListener("pointerup", (event) => endDrag(event, true));
els.canvas.addEventListener("pointercancel", (event) => endDrag(event, false));

/* ---------- voice ---------- */

async function toggleRecording() {
  if (state.recorder) { state.recorder.stop(); return; }
  if (!state.video) return;
  clearMessage();
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    notify("Voice recording is not available in this browser. Note that microphones only work on " +
      "http://localhost or over HTTPS.", "error");
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (error) {
    const denied = error.name === "NotAllowedError" || error.name === "SecurityError";
    notify(denied
      ? "Microphone permission was denied. Allow microphone access for this page in the browser's site settings, then try again."
      : error.name === "NotFoundError" ? "No microphone was found on this device."
      : `Could not start the microphone: ${error.message}`, "error");
    return;
  }
  els.video.pause();
  const frameIndex = state.frame, chunks = [];
  const recorder = new MediaRecorder(stream);
  state.recorder = recorder;
  recorder.addEventListener("dataavailable", (e) => { if (e.data.size) chunks.push(e.data); });
  recorder.addEventListener("stop", () => {
    clearTimeout(timer);
    stream.getTracks().forEach((t) => t.stop());
    state.recorder = null;
    els.record.classList.remove("recording");
    els.record.textContent = "● Record command";
    els.recordInfo.textContent = "Transcribing…";
    const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
    const form = new FormData();
    form.append("audio", blob, "command.webm");
    form.append("frame_index", String(frameIndex));
    form.append("threshold", els.threshold.value);
    newTarget(async () => {
      try {
        const target = await api(`/api/videos/${state.video.video_id}/targets/voice`, { method: "POST", body: form });
        state.lastText = target.transcript;
        return target;
      } finally {
        els.recordInfo.textContent = "Say for example “find the red car”.";
      }
    });
  });
  recorder.start();
  const timer = setTimeout(() => recorder.state === "recording" && recorder.stop(), MAX_RECORD_MS);
  els.record.classList.add("recording");
  els.record.textContent = "■ Stop recording";
  els.recordInfo.textContent = "Listening… speak, then press stop.";
}
els.record.addEventListener("click", toggleRecording);

/* ---------- tracking ---------- */

function startTracking() {
  const multi = state.tab === "yolo";
  const target = state.target;
  if (multi ? !(state.video && state.settings && state.settings.yolo_available)
    : !target || target.selected_index == null) return;
  const classes = multi ? selectedClasses() : null;
  if (multi && !classes.length) { notify("Tick at least one class to track.", "warn"); return; }
  stopTracking();
  clearMessage();
  clearResults();
  state.streamKind = multi ? "multi" : "single";
  // Track all starts from the frame on screen (from the beginning if the video is at its end).
  state.startFrame = multi ? (state.frame >= lastFrame() ? 0 : state.frame) : target.frame_index;
  const fromFrame = state.startFrame;
  state.tracking = true;
  els.start.disabled = true;
  els.stop.disabled = false;
  refreshStart();
  updateCanvasMode();
  els.video.pause();
  seekToFrame(fromFrame);

  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const path = multi ? `/api/ws/track-all/${state.video.video_id}` : `/api/ws/track/${target.target_id}`;
  const ws = new WebSocket(`${scheme}://${location.host}${path}`);
  state.ws = ws;
  ws.addEventListener("open", () => {
    const message = { action: "start", from_frame: fromFrame };
    if (multi) {
      message.conf = Number(els.yoloConf.value);
      message.classes = classes;
    } else if (target.mode !== "box") {
      message.threshold = Number(els.threshold.value);
    }
    ws.send(JSON.stringify(message));
    state.waiting = true; // play as soon as the first results are buffered
    refreshBusy();
    draw();
  });
  ws.addEventListener("message", (event) => {
    if (state.ws !== ws) return;
    const m = JSON.parse(event.data);
    if (m.error) { notify(m.error, "error"); finishStream(ws); return; }
    if (m.done) { state.streamDone = true; finishStream(ws); return; }
    if (m.stopped) return;
    state.results.set(m.frame_index, m);
    state.lastReceived = m.frame_index;
    if (m.objects) {
      for (const o of m.objects) {
        if (!state.unique.has(o.label)) state.unique.set(o.label, new Set());
        state.unique.get(o.label).add(o.id);
      }
      if (state.results.size === 1) updateCanvasMode();
    }
    if (m.frame_index === state.frame) draw(); else updateStatus(state.results.get(state.frame));
    maybeResume();
  });
  ws.addEventListener("close", () => {
    if (state.ws !== ws) return; // closed by us
    const unexpected = state.tracking && !state.streamDone;
    finishStream(ws);
    if (unexpected) notify("Connection to the server was lost; tracking stopped. Results received so far are kept. " +
      "Check that the server is running, then press “Start tracking” again.", "error");
  });
}

function finishStream(ws) {
  if (state.ws === ws) state.ws = null;
  try { ws.close(); } catch { /* already closed */ }
  state.tracking = false;
  els.stop.disabled = true;
  refreshStart();
  maybeResume();
  updateCanvasMode();
  draw();
}

function stopTracking() {
  const ws = state.ws;
  if (ws) {
    state.ws = null;
    try { if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ action: "stop" })); } catch { /* ignore */ }
    finishStream(ws);
  }
  state.waiting = false;
  refreshBusy();
}

els.start.addEventListener("click", startTracking);
els.stop.addEventListener("click", () => { stopTracking(); els.video.pause(); });

/* ---------- init ---------- */

(async function init() {
  startFrameClock();
  try {
    const s = await api("/api/settings");
    state.settings = s;
    els.threshold.value = String(s.text_threshold);
    els.thresholdValue.textContent = s.text_threshold.toFixed(2);
    els.env.textContent = `${s.detector_model}${s.yolo_available ? ` + YOLO ${s.yolo_model}` : ""} · ${s.device}`;
    setupYolo(s);
    if (s.library_available) await loadLibrary();
    if (!s.ffmpeg_available) els.recordInfo.textContent = "ffmpeg is not installed on the server: voice mode is unavailable.";
  } catch (error) {
    notify(error.message, "error");
  }
})();
