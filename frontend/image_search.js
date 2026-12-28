"use strict";
/* Multimodal Image Corpus Search (EmbeddingGemma 2) — completely separate from app.js
 * so existing Video Tracker behavior is untouched.
 */
(function () {
  const byId = (id) => document.getElementById(id);

  const ui = {
    modeVideo: byId("mode-video"),
    modeImages: byId("mode-images"),
    viewVideo: byId("view-video"),
    viewImages: byId("view-images"),
    message: byId("message"),
    messageText: byId("message-text"),

    stage: byId("img-stage"),
    resultsTitle: byId("img-results-title"),
    resultsMeta: byId("img-results-meta"),
    refChip: byId("img-ref-chip"),
    refThumb: byId("img-ref-thumb"),
    refLabel: byId("img-ref-label"),
    showAll: byId("img-show-all"),
    placeholder: byId("img-placeholder"),
    placeholderText: byId("img-placeholder-text"),
    placeholderIndex: byId("img-placeholder-index"),
    grid: byId("img-grid"),
    pager: byId("img-pager"),
    pagerMeta: byId("img-pager-meta"),
    loadMore: byId("img-load-more"),
    busy: byId("img-busy"),
    busyText: byId("img-busy-text"),

    corpusCard: byId("img-corpus-card"),
    statusNote: byId("img-status-note"),
    model: byId("img-model"),
    count: byId("img-count"),
    pending: byId("img-pending"),
    uploadFiles: byId("img-upload-files"),
    uploadFolder: byId("img-upload-folder"),
    syncBtn: byId("img-sync-btn"),
    rebuildBtn: byId("img-rebuild-btn"),

    queryCard: byId("img-query-card"),
    textForm: byId("img-tab-text"),
    queryText: byId("img-query-text"),
    queryFile: byId("img-query-file"),
    queryImageGo: byId("img-query-image-go"),
    queryPreview: byId("img-query-preview"),
    queryPreviewImg: byId("img-query-preview-img"),
    queryPreviewName: byId("img-query-preview-name"),
    record: byId("img-record"),
    recordInfo: byId("img-record-info"),
    interval: byId("img-interval"),
    intervalVideo: byId("img-interval-video"),
    intervalFrom: byId("img-interval-from"),
    intervalTo: byId("img-interval-to"),
    intervalUnit: byId("img-interval-unit"),
    intervalFps: byId("img-interval-fps"),
    intervalFpsRow: byId("img-interval-fps-row"),
    intervalNote: byId("img-interval-note"),
    intervalClear: byId("img-interval-clear"),
    topK: byId("img-topk"),
    topKValue: byId("img-topk-value"),
    minScore: byId("img-min-score"),
    minScoreValue: byId("img-min-score-value"),
    searchFacts: byId("img-search-facts"),
    heardLabel: byId("img-heard-label"),
    heard: byId("img-heard"),
    matchSummary: byId("img-match-summary"),

    lightbox: byId("img-lightbox"),
    lbTitle: byId("img-lb-title"),
    lbMeta: byId("img-lb-meta"),
    lbImg: byId("img-lb-img"),
    lbSimilar: byId("img-lb-similar"),
    lbOpen: byId("img-lb-open"),
    lbClose: byId("img-lb-close"),
  };

  const MAX_RECORD_MS = 10000;
  const PAGE_SIZE = 24;     // images shown at first and per "Load more"

  const imgState = {
    mode: "video",
    tab: "text",
    status: null,          // last GET /api/images/status
    browseImages: [],      // loaded pages of corpus images for browse view
    browseTotal: 0,
    browseHasMore: false,
    searchResult: null,    // last ImageSearchOut or null when browsing full corpus
    refPreviewUrl: null,   // object URL or thumb URL shown in refChip
    queryFile: null,       // File selected in Image tab
    queryPreviewUrl: null, // object URL for queryFile preview
    lastTextQuery: null,
    recorder: null,
    lightboxImage: null,
    busyCount: 0,
    cancelReveal: null,    // drops matches whose thumbnails are still loading
    gridRun: 0,            // changes whenever the grid is cleared; late thumbnails of an old grid are ignored
    search: null,          // AbortController of the search in progress
    pendingRun: 0,
    scopes: [{}],          // what each entry of the interval's video list stands for
    fps: {},               // frames per second of each collection
    fpsEdited: {},         // the ones changed by hand; they survive a refresh
  };

  /* ---------- notifications & busy ---------- */

  function showNotice(text, kind = "info") {
    ui.messageText.textContent = text;
    ui.message.dataset.kind = kind;
    ui.message.hidden = false;
  }

  function hideNotice() {
    ui.message.hidden = true;
  }

  function pushBusy(label) {
    imgState.busyCount++;
    ui.busyText.textContent = label || "Working…";
    ui.busy.hidden = false;
  }

  function popBusy() {
    imgState.busyCount = Math.max(0, imgState.busyCount - 1);
    if (imgState.busyCount === 0) ui.busy.hidden = true;
  }

  async function requestJson(path, options = {}, busyLabel = "Working…") {
    pushBusy(busyLabel);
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
      popBusy();
    }
  }

  const postJson = (path, data, busyLabel) =>
    requestJson(
      path,
      { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) },
      busyLabel
    );

  /* ---------- top-bar mode switch ---------- */

  function setMode(mode) {
    imgState.mode = mode;
    const isImages = mode === "images";
    ui.viewVideo.hidden = isImages;
    ui.viewImages.hidden = !isImages;
    ui.modeVideo.classList.toggle("active", !isImages);
    ui.modeImages.classList.toggle("active", isImages);
    ui.modeVideo.setAttribute("aria-selected", String(!isImages));
    ui.modeImages.setAttribute("aria-selected", String(isImages));
    if (isImages) {
      refreshStatus();
    }
  }

  ui.modeVideo.addEventListener("click", () => setMode("video"));
  ui.modeImages.addEventListener("click", () => setMode("images"));

  /* ---------- query sub-tabs ---------- */

  document.querySelectorAll(".img-tab").forEach((tab) =>
    tab.addEventListener("click", () => {
      imgState.tab = tab.dataset.imgTab;
      document.querySelectorAll(".img-tab").forEach((t) => {
        const active = t === tab;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", String(active));
        byId(`img-tab-${t.dataset.imgTab}`).hidden = !active;
      });
    })
  );

  /* ---------- sliders ---------- */

  function currentMinScore() {
    const val = Number(ui.minScore.value);
    return val <= 0 ? -1.0 : val;
  }

  ui.topK.addEventListener("input", () => {
    ui.topKValue.textContent = ui.topK.value;
  });

  ui.minScore.addEventListener("input", () => {
    const val = Number(ui.minScore.value);
    ui.minScoreValue.textContent = val <= 0 ? "any" : val.toFixed(2);
  });

  const rerunIfTextActive = () => {
    if (imgState.searchResult && imgState.searchResult.mode === "text" && imgState.lastTextQuery) {
      runTextSearch(imgState.lastTextQuery);
    }
  };
  ui.topK.addEventListener("change", rerunIfTextActive);
  ui.minScore.addEventListener("change", rerunIfTextActive);

  /* ---------- interval (which video, from where to where) ---------- */

  /* 75.4 -> "1:15.4" */
  function formatTime(seconds) {
    const tenths = Math.round(seconds * 10);
    const minutes = Math.floor(tenths / 600);
    const rest = (tenths % 600) / 10;
    return `${minutes}:${rest < 10 ? "0" : ""}${Number.isInteger(rest) ? rest : rest.toFixed(1)}`;
  }

  /* "1:30", "0:01:30" or "90" -> 90; null when it is not a time */
  function parseTime(text) {
    if (!/^\d+(:\d{1,2}){0,2}([.,]\d+)?$/.test(text)) return null;
    return text.replace(",", ".").split(":").reduce((total, part) => total * 60 + Number(part), 0);
  }

  /* What is picked in the first list: {} (everything), {source} or {source, video} */
  const pickedScope = () => imgState.scopes[Number(ui.intervalVideo.value)] || {};

  /* The one collection the frame-rate field is about, or null when several are searched together. */
  function fpsSource() {
    const { source } = pickedScope();
    if (source) return source;
    const sources = [...new Set(imgState.scopes.map((scope) => scope.source).filter(Boolean))];
    return sources.length === 1 ? sources[0] : null;
  }

  /* The interval for the server, or null for the whole corpus. Throws a readable Error if it is not valid. */
  function readInterval() {
    if (ui.interval.hidden) return null;
    const interval = { ...pickedScope() };
    const byTime = ui.intervalUnit.value === "time";
    const parse = (text) => {
      if (byTime) {
        const seconds = parseTime(text);
        if (seconds === null) throw new Error(`“${text}” is not a time. Use minutes:seconds, e.g. 1:30.`);
        return seconds;
      }
      if (!/^\d+$/.test(text)) throw new Error(`“${text}” is not a frame number.`);
      return Number(text);
    };
    const fromText = ui.intervalFrom.value.trim();
    const toText = ui.intervalTo.value.trim();
    const from = fromText ? parse(fromText) : null;
    const to = toText ? parse(toText) : null;
    if (from !== null && to !== null && to < from) throw new Error("The interval ends before it starts.");
    if (from !== null) interval[byTime ? "time_from" : "frame_from"] = from;
    if (to !== null) interval[byTime ? "time_to" : "frame_to"] = to;
    if (!Object.keys(interval).length) return null;
    if (byTime && (from !== null || to !== null)) {
      if (!ui.intervalFpsRow.hidden && !(Number(ui.intervalFps.value) > 0)) {
        throw new Error("Enter the video's frames per second first.");
      }
      interval.fps = imgState.fps;
    }
    return interval;
  }

  const sourceLabel = (source) =>
    source === "folder" ? "My images" : source === "upload" ? "Uploads" : source.toUpperCase();

  function videoLabel(name) {
    // "Oturum_1_frame_*" -> "Oturum 1", "bird1/*" -> "bird1". Frames named just "frame_000001" or
    // "frame_000001_2" have no video name, so the file pattern is shown.
    const label = name.replace(/_?frame[_-]?\*/i, "").replace(/\/\*$/, "").replace(/_/g, " ").trim();
    return /[a-z]/i.test(label) ? label : name;
  }

  function renderIntervalOptions(status) {
    const videos = status.videos || [];
    ui.interval.hidden = !videos.length;
    imgState.fps = { ...(status.frame_fps || {}), ...imgState.fpsEdited };
    if (!videos.length) return;
    const picked = JSON.stringify(pickedScope());
    const bySource = new Map();
    videos.forEach((v) => bySource.set(v.source, [...(bySource.get(v.source) || []), v]));

    const scopes = [{}];
    const addOption = (parent, text, scope) => {
      parent.append(new Option(text, String(scopes.length)));
      scopes.push(scope);
    };
    const nodes = [new Option(`All ${videos.length} videos`, "0")];
    bySource.forEach((list, source) => {
      const group = document.createElement("optgroup");
      group.label = sourceLabel(source);
      if (bySource.size > 1) addOption(group, `All of ${sourceLabel(source)}`, { source });
      list.forEach((v) =>
        addOption(group, `${videoLabel(v.name)} (frames ${v.first_frame}–${v.last_frame})`, { source, video: v.name })
      );
      nodes.push(group);
    });
    imgState.scopes = scopes;
    ui.intervalVideo.replaceChildren(...nodes);
    ui.intervalVideo.value = String(Math.max(0, scopes.findIndex((scope) => JSON.stringify(scope) === picked)));
    showFps();
    updateIntervalNote();
  }

  /* Show the frame rate of the picked collection. With several at once, each keeps its own. */
  function showFps() {
    const source = fpsSource();
    ui.intervalFpsRow.hidden = ui.intervalUnit.value !== "time" || !source;
    if (source) ui.intervalFps.value = imgState.fps[source] ?? "";
  }

  function updateIntervalNote() {
    const byTime = ui.intervalUnit.value === "time";
    ui.intervalFrom.placeholder = byTime ? "0:00" : "0";
    ui.intervalTo.placeholder = "end";
    try {
      readInterval();
      const from = ui.intervalFrom.value.trim();
      const to = ui.intervalTo.value.trim();
      const { source, video } = pickedScope();
      const where = video ? "this video" : source ? `every video in ${sourceLabel(source)}` : "every video";
      ui.intervalNote.textContent = from || to
        ? `Searches ${byTime ? "" : "frames "}${from || (byTime ? "0:00" : "0")} to ${to || "the end"} of ${where}`
        : video ? "Searches this whole video" : source ? `Searches all of ${sourceLabel(source)}` : "Searches everything";
      delete ui.intervalNote.dataset.kind;
      return true;
    } catch (error) {
      ui.intervalNote.textContent = error.message;
      ui.intervalNote.dataset.kind = "warn";
      return false;
    }
  }

  /* Run ``search(interval)`` unless the interval has a mistake; then say what it is. */
  function withInterval(search) {
    let interval;
    try {
      interval = readInterval();
    } catch (error) {
      showNotice(error.message, "warn");
      return undefined;
    }
    return search(interval);
  }

  function appendInterval(form, interval) {
    if (interval) form.append("interval", JSON.stringify(interval));
  }

  ui.intervalFps.addEventListener("input", () => {
    const source = fpsSource();
    const fps = Number(ui.intervalFps.value);
    if (source && fps > 0) imgState.fps[source] = imgState.fpsEdited[source] = fps;
    updateIntervalNote();
  });
  [ui.intervalFrom, ui.intervalTo].forEach((input) => input.addEventListener("input", updateIntervalNote));
  ui.intervalVideo.addEventListener("change", showFps);
  [ui.intervalVideo, ui.intervalFrom, ui.intervalTo, ui.intervalFps].forEach((input) =>
    input.addEventListener("change", () => {
      if (updateIntervalNote()) rerunIfTextActive();
    })
  );
  ui.intervalUnit.addEventListener("change", () => {
    // "300" means something else in the other unit, so start clean instead of guessing.
    const hadRange = ui.intervalFrom.value || ui.intervalTo.value;
    ui.intervalFrom.value = ui.intervalTo.value = "";
    showFps();
    updateIntervalNote();
    if (hadRange) rerunIfTextActive();
  });
  ui.intervalClear.addEventListener("click", () => {
    ui.intervalVideo.value = "0";
    ui.intervalFrom.value = ui.intervalTo.value = "";
    showFps();
    updateIntervalNote();
    rerunIfTextActive();
  });

  /* "out of 450 images in the interval (18,012 indexed)" */
  function scopeText(result) {
    const indexed = result.indexed_count.toLocaleString();
    return result.searched_count < result.indexed_count
      ? `out of ${result.searched_count.toLocaleString()} images in the interval (${indexed} indexed)`
      : `out of ${indexed} indexed`;
  }

  /* ---------- corpus status & rendering ---------- */

  async function refreshStatus() {
    try {
      // The gallery comes from the preloaded index. Counting new files means walking the whole image
      // folder (slow on Google Drive), so that runs afterwards without holding anything up.
      const s = await requestJson(
        `/api/images/status?offset=0&limit=${PAGE_SIZE}&check_pending=false`, {}, "Loading image corpus…"
      );
      imgState.status = s;
      imgState.browseImages = s.images || [];
      imgState.browseTotal = s.indexed_count || 0;
      imgState.browseHasMore = Boolean(s.has_more);
      renderStatus();
      if (!imgState.searchResult) renderGallery();
      refreshPending();
    } catch (error) {
      showNotice(error.message, "error");
    }
  }

  async function refreshPending() {
    const run = ++imgState.pendingRun;
    try {
      const response = await fetch("/api/images/pending");
      if (!response.ok) return;
      const { pending_count: pending } = await response.json();
      if (run !== imgState.pendingRun || !imgState.status) return;
      imgState.status.pending_count = pending;
      renderStatus();
      // With nothing indexed yet, the placeholder offers to index the files that were just found.
      if (!imgState.searchResult && !imgState.browseImages.length) renderGallery();
    } catch {
      // Only a counter: the gallery and search work without it.
    }
  }

  function renderStatus() {
    const s = imgState.status;
    if (!s) return;

    ui.model.textContent = s.model + (s.model_loaded ? " (loaded)" : " (lazy)");
    const dimText = s.embedding_dim ? ` · ${s.embedding_dim}-d` : "";
    const srcEntries = Object.entries(s.sources || {});
    const srcText = srcEntries.length > 1
      ? ` (${srcEntries.map(([k, v]) => `${k}: ${v.toLocaleString()}`).join(", ")})`
      : "";
    ui.count.textContent = `${s.indexed_count.toLocaleString()} image${s.indexed_count === 1 ? "" : "s"}${dimText}${srcText}`;
    ui.pending.textContent = s.pending_count == null
      ? "checking…"
      : s.pending_count > 0 ? `${s.pending_count.toLocaleString()} unindexed` : "0";

    if (!s.available) {
      ui.statusNote.textContent = s.error || "Image Search is unavailable on this server.";
      ui.statusNote.dataset.kind = "warn";
    } else if (s.pending_count > 0) {
      ui.statusNote.textContent = `${s.pending_count} image(s) on disk are ready to index.`;
      delete ui.statusNote.dataset.kind;
    } else {
      ui.statusNote.textContent = s.image_dir_configured
        ? "Connected to server image folder and browser uploads."
        : "Upload images or a folder below (or set TRACKER_IMAGE_DIR for a server folder).";
      delete ui.statusNote.dataset.kind;
    }

    ui.syncBtn.disabled = !s.available;
    ui.rebuildBtn.disabled = !s.available;
    ui.syncBtn.textContent = s.pending_count > 0 ? `Index corpus (${s.pending_count} new)` : "Index / Sync corpus";
    ui.placeholderIndex.hidden = !(s.available && s.pending_count > 0);
    ui.placeholderIndex.textContent = `Index ${s.pending_count} image${s.pending_count === 1 ? "" : "s"}`;

    renderIntervalOptions(s);
    const canSearch = s.available && s.indexed_count > 0;
    ui.queryCard.setAttribute("aria-disabled", canSearch ? "false" : "true");
  }

  function clearRefChip() {
    if (imgState.refPreviewUrl && imgState.refPreviewUrl.startsWith("blob:")) {
      URL.revokeObjectURL(imgState.refPreviewUrl);
    }
    imgState.refPreviewUrl = null;
    ui.refChip.hidden = true;
  }

  function setRefChip(src, label) {
    clearRefChip();
    imgState.refPreviewUrl = src;
    ui.refThumb.src = src;
    ui.refLabel.textContent = label;
    ui.refChip.hidden = false;
  }

  /* Empty the grid and drop its unfinished thumbnail downloads, so they don't delay the next ones. */
  function clearGrid() {
    imgState.gridRun++;
    if (imgState.cancelReveal) imgState.cancelReveal();
    imgState.cancelReveal = null;
    ui.grid.querySelectorAll("img").forEach((img) => {
      if (!img.complete) img.removeAttribute("src");
    });
    ui.grid.replaceChildren();
  }

  /* Show every match the moment its picture is ready; a slow one never holds back the others.
   * Cards are inserted by rank, so the best match still ends up first. */
  function revealHits(result) {
    clearGrid();
    const run = imgState.gridRun;
    const total = result.hits.length;
    let shown = 0;
    const waiting = new Set(); // keeps cards that are not on the page yet reachable while they load
    const updateMeta = () => {
      const count = shown < total ? `Showing ${shown} of ${total} matches so far` : `${total} match${total === 1 ? "" : "es"}`;
      ui.resultsMeta.textContent =
        `${count} ${scopeText(result)} (${result.elapsed_seconds.toFixed(2)}s)`;
    };
    updateMeta();
    result.hits.forEach((hit, idx) => {
      const rank = idx + 1;
      const card = makeCard(hit.image, rank, hit.score, true);
      card.dataset.rank = String(rank);
      waiting.add(card);
      const img = card.querySelector("img");
      const reveal = () => {
        if (!waiting.delete(card)) return;
        if (run !== imgState.gridRun) return;
        const next = [...ui.grid.children].find((other) => Number(other.dataset.rank) > rank);
        ui.grid.insertBefore(card, next || null);
        shown++;
        updateMeta();
      };
      img.addEventListener("load", reveal);
      img.addEventListener("error", reveal); // still list a match whose picture cannot be shown
      if (img.complete) reveal();
    });
    imgState.cancelReveal = () => {
      waiting.forEach((card) => card.querySelector("img").removeAttribute("src"));
      waiting.clear();
    };
  }

  function makeCard(item, rank, score, eager = false) {
    const card = document.createElement("article");
    card.className = "img-card";

    const thumbWrap = document.createElement("div");
    thumbWrap.className = "img-thumb-wrap";
    thumbWrap.setAttribute("role", "button");
    thumbWrap.tabIndex = 0;
    thumbWrap.title = `${item.rel_path} (${item.width}×${item.height})`;

    const img = document.createElement("img");
    img.alt = item.name;
    img.loading = eager ? "eager" : "lazy"; // set before src; lazy images off the page would never load
    img.decoding = "async";
    img.src = item.thumb_url;
    thumbWrap.append(img);

    if (score != null) {
      const badge = document.createElement("span");
      badge.className = "img-score-badge";
      badge.textContent = `#${rank} · ${score.toFixed(3)}`;
      thumbWrap.append(badge);
    }

    const srcBadge = document.createElement("span");
    srcBadge.className = "img-source-badge";
    srcBadge.textContent = item.source || "folder";
    thumbWrap.append(srcBadge);

    const openPreview = () => openLightbox(item, score);
    thumbWrap.addEventListener("click", openPreview);
    thumbWrap.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openPreview();
      }
    });

    const foot = document.createElement("div");
    foot.className = "img-card-foot";

    const name = document.createElement("div");
    name.className = "img-card-name";
    name.textContent = item.name;
    name.title = item.rel_path;

    const actions = document.createElement("div");
    actions.className = "img-card-actions";

    const dims = document.createElement("span");
    const fps = imgState.fps[item.source];
    dims.textContent = item.frame == null
      ? `${item.width}×${item.height}`
      : `${fps ? `${formatTime(item.frame / fps)} · ` : ""}#${item.frame}`;
    if (item.frame != null) dims.title = `Frame ${item.frame} of ${item.video}`;

    const btnGroup = document.createElement("div");
    btnGroup.className = "row";
    btnGroup.style.gap = "4px";

    const simBtn = document.createElement("button");
    simBtn.type = "button";
    simBtn.className = "btn-mini";
    simBtn.textContent = "Similar";
    simBtn.title = "Find images visually similar to this one";
    simBtn.addEventListener("click", () => runSimilarSearch(item));
    btnGroup.append(simBtn);

    if (item.source === "upload") {
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn-mini danger";
      delBtn.textContent = "×";
      delBtn.title = "Remove uploaded image";
      delBtn.setAttribute("aria-label", `Remove ${item.name}`);
      delBtn.addEventListener("click", () => deleteUpload(item));
      btnGroup.append(delBtn);
    }

    actions.append(dims, btnGroup);
    foot.append(name, actions);
    card.append(thumbWrap, foot);
    return card;
  }

  function updatePager() {
    if (imgState.searchResult || !imgState.browseHasMore) {
      ui.pager.hidden = true;
      return;
    }
    const shown = imgState.browseImages.length;
    const total = imgState.browseTotal;
    const remaining = Math.max(0, total - shown);
    const nextBatch = Math.min(PAGE_SIZE, remaining);
    ui.pagerMeta.textContent = `Showing ${shown.toLocaleString()} of ${total.toLocaleString()} images`;
    ui.loadMore.textContent = `Load ${nextBatch} more`;
    ui.pager.hidden = false;
  }

  async function loadMoreImages() {
    if (!imgState.browseHasMore) return;
    hideNotice();
    try {
      const offset = imgState.browseImages.length;
      const run = imgState.gridRun;
      const page = await requestJson(
        `/api/images/list?offset=${offset}&limit=${PAGE_SIZE}`,
        {},
        "Loading more images…"
      );
      if (run !== imgState.gridRun) return; // a search or refresh replaced the gallery meanwhile
      const added = page.images || [];
      imgState.browseImages.push(...added);
      imgState.browseTotal = page.total;
      imgState.browseHasMore = Boolean(page.has_more);
      added.forEach((item) => ui.grid.append(makeCard(item, null, null)));
      const shown = imgState.browseImages.length;
      ui.resultsMeta.textContent = imgState.browseHasMore
        ? `Showing ${shown.toLocaleString()} of ${page.total.toLocaleString()} indexed images · click any image to inspect or find similar`
        : `${page.total.toLocaleString()} indexed image${page.total === 1 ? "" : "s"} · click any image to inspect or find similar`;
      updatePager();
    } catch (error) {
      showNotice(error.message, "error");
    }
  }

  ui.loadMore.addEventListener("click", loadMoreImages);

  function renderGallery() {
    const s = imgState.status;
    const result = imgState.searchResult;
    clearGrid();

    if (result) {
      ui.showAll.hidden = false;
      ui.pager.hidden = true;
      const modeLabel = result.mode === "voice" ? "Voice" : result.mode === "image" ? "Similar to" : "Query";
      ui.resultsTitle.textContent = `${modeLabel}: “${result.query || ""}”`;
      ui.resultsMeta.textContent =
        `0 matches ${scopeText(result)} (${result.elapsed_seconds.toFixed(2)}s)`;

      ui.searchFacts.hidden = false;
      const hasTranscript = result.transcript != null;
      ui.heardLabel.hidden = ui.heard.hidden = !hasTranscript;
      ui.heard.textContent = hasTranscript ? `“${result.transcript}”` : "";
      ui.matchSummary.textContent = result.hits.length
        ? `Top score ${result.hits[0].score.toFixed(3)} · ${result.hits.length} shown`
        : "No images passed the minimum similarity filter";

      if (!result.hits.length) {
        ui.grid.hidden = true;
        ui.placeholder.hidden = false;
        ui.placeholderText.textContent = result.searched_count === 0
          ? "There are no images in this interval. Check the video and the start and end."
          : "No corpus images matched above the current Min similarity. Lower Min similarity or try another query.";
        ui.placeholderIndex.hidden = true;
        return;
      }

      ui.placeholder.hidden = true;
      ui.grid.hidden = false;
      revealHits(result);
      return;
    }

    // Browsing indexed corpus images (paginated)
    ui.showAll.hidden = true;
    clearRefChip();
    ui.searchFacts.hidden = true;

    const images = imgState.browseImages;
    const total = imgState.browseTotal;
    ui.resultsTitle.textContent = "Image corpus";
    ui.resultsMeta.textContent = total
      ? imgState.browseHasMore
        ? `Showing ${images.length.toLocaleString()} of ${total.toLocaleString()} indexed images · click any image to inspect or find similar`
        : `${total.toLocaleString()} indexed image${total === 1 ? "" : "s"} · click any image to inspect or find similar`
      : s && s.pending_count > 0
        ? `${s.pending_count.toLocaleString()} image(s) waiting to be indexed`
        : "No images indexed yet";

    if (!images.length) {
      ui.grid.hidden = true;
      ui.pager.hidden = true;
      ui.placeholder.hidden = false;
      ui.placeholderText.textContent =
        s && s.pending_count > 0
          ? `${s.pending_count.toLocaleString()} image(s) found on the server. Click below to compute EmbeddingGemma vectors.`
          : "Upload images (or drop them here) to create embeddings and search your corpus.";
      ui.placeholderIndex.hidden = !(s && s.available && s.pending_count > 0);
      return;
    }

    ui.placeholder.hidden = true;
    ui.grid.hidden = false;
    images.forEach((item) => ui.grid.append(makeCard(item, null, null)));
    updatePager();
  }

  ui.showAll.addEventListener("click", () => {
    if (imgState.search) imgState.search.abort();
    imgState.search = null;
    imgState.searchResult = null;
    imgState.lastTextQuery = null;
    renderGallery();
  });

  /* ---------- indexing & uploads ---------- */

  async function runIndex(rebuild = false) {
    hideNotice();
    try {
      const label = rebuild
        ? "Rebuilding all image embeddings with EmbeddingGemma…"
        : "Indexing corpus images with EmbeddingGemma…";
      const stats = await postJson("/api/images/index", { rebuild }, label);
      imgState.searchResult = null;
      await refreshStatus();
      showNotice(
        `Index ready: ${stats.total_indexed} image${stats.total_indexed === 1 ? "" : "s"} ` +
          `(${stats.newly_indexed} new, ${stats.reused} cached` +
          `${stats.failed ? `, ${stats.failed} skipped` : ""}) in ${stats.elapsed_seconds.toFixed(1)}s.`
      );
    } catch (error) {
      showNotice(error.message, "error");
    }
  }

  ui.syncBtn.addEventListener("click", () => runIndex(false));
  ui.placeholderIndex.addEventListener("click", () => runIndex(false));
  ui.rebuildBtn.addEventListener("click", () => runIndex(true));

  async function uploadImages(fileList) {
    const files = [...(fileList || [])].filter((f) => f && f.size > 0);
    if (!files.length) return;
    hideNotice();
    const form = new FormData();
    files.forEach((f) => form.append("files", f, f.name));
    try {
      const out = await requestJson(
        "/api/images/upload",
        { method: "POST", body: form },
        `Embedding ${files.length} uploaded image${files.length === 1 ? "" : "s"}…`
      );
      imgState.searchResult = null;
      await refreshStatus();
      const skipNote = out.skipped.length ? ` (${out.skipped.length} skipped)` : "";
      showNotice(`Added ${out.added.length} image${out.added.length === 1 ? "" : "s"} to corpus${skipNote}.`);
    } catch (error) {
      showNotice(error.message, "error");
    }
  }

  ui.uploadFiles.addEventListener("change", () => {
    uploadImages(ui.uploadFiles.files);
    ui.uploadFiles.value = "";
  });
  ui.uploadFolder.addEventListener("change", () => {
    uploadImages(ui.uploadFolder.files);
    ui.uploadFolder.value = "";
  });

  ui.stage.addEventListener("dragover", (e) => {
    e.preventDefault();
    ui.stage.classList.add("dragover");
  });
  ui.stage.addEventListener("dragleave", () => ui.stage.classList.remove("dragover"));
  ui.stage.addEventListener("drop", (e) => {
    e.preventDefault();
    ui.stage.classList.remove("dragover");
    uploadImages(e.dataTransfer.files);
  });

  async function deleteUpload(item) {
    hideNotice();
    try {
      await requestJson(`/api/images/${item.image_id}`, { method: "DELETE" }, "Removing image…");
      if (imgState.searchResult) {
        imgState.searchResult.hits = imgState.searchResult.hits.filter((h) => h.image.image_id !== item.image_id);
      }
      await refreshStatus();
      renderGallery();
      showNotice(`Removed ${item.name} from the corpus.`);
    } catch (error) {
      showNotice(error.message, "error");
    }
  }

  /* ---------- text / image / similar / voice search ---------- */

  /* Run one search and show its result. A newer search replaces one that is still running. */
  async function runSearch(path, options, busyLabel, onResult) {
    if (imgState.search) imgState.search.abort();
    const control = new AbortController();
    imgState.search = control;
    try {
      const out = await requestJson(path, { ...options, signal: control.signal }, busyLabel);
      if (imgState.search !== control) return;
      imgState.searchResult = out;
      if (onResult) onResult(out);
      renderGallery();
    } catch (error) {
      if (imgState.search === control) showNotice(error.message, "error");
    } finally {
      if (imgState.search === control) imgState.search = null;
    }
  }

  const jsonBody = (data) => ({
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });

  async function runTextSearch(query) {
    hideNotice();
    imgState.lastTextQuery = query;
    await withInterval((interval) => {
      clearRefChip();
      return runSearch(
        "/api/images/search/text",
        jsonBody({ query, top_k: Number(ui.topK.value), min_score: currentMinScore(), interval }),
        "Searching image corpus…"
      );
    });
  }

  ui.textForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = ui.queryText.value.trim();
    if (!q) {
      showNotice("Type a search query first, e.g. “red car”.", "warn");
      return;
    }
    runTextSearch(q);
  });

  ui.queryFile.addEventListener("change", () => {
    const file = ui.queryFile.files[0];
    if (!file) return;
    if (imgState.queryPreviewUrl) URL.revokeObjectURL(imgState.queryPreviewUrl);
    imgState.queryFile = file;
    imgState.queryPreviewUrl = URL.createObjectURL(file);
    ui.queryPreviewImg.src = imgState.queryPreviewUrl;
    ui.queryPreviewName.textContent = file.name;
    ui.queryPreview.hidden = false;
    ui.queryImageGo.disabled = false;
  });

  ui.queryImageGo.addEventListener("click", async () => {
    if (!imgState.queryFile) return;
    hideNotice();
    imgState.lastTextQuery = null;
    const form = new FormData();
    const file = imgState.queryFile;
    form.append("file", file, file.name);
    form.append("top_k", ui.topK.value);
    form.append("min_score", String(currentMinScore()));
    await withInterval((interval) => {
      appendInterval(form, interval);
      return runSearch("/api/images/search/image", { method: "POST", body: form }, "Searching similar images…", () =>
        setRefChip(URL.createObjectURL(file), file.name)
      );
    });
  });

  async function runSimilarSearch(item) {
    hideNotice();
    imgState.lastTextQuery = null;
    await withInterval((interval) =>
      runSearch(
        `/api/images/search/similar/${item.image_id}`,
        jsonBody({ top_k: Number(ui.topK.value), min_score: currentMinScore(), interval }),
        `Finding images similar to ${item.name}…`,
        () => setRefChip(item.thumb_url, item.name)
      )
    );
  }

  async function toggleVoiceSearch() {
    if (imgState.recorder) {
      imgState.recorder.stop();
      return;
    }
    hideNotice();
    if (!navigator.mediaDevices || !window.MediaRecorder) {
      showNotice(
        "Voice recording is not available in this browser. Microphones only work on http://localhost or HTTPS.",
        "error"
      );
      return;
    }
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (error) {
      const denied = error.name === "NotAllowedError" || error.name === "SecurityError";
      showNotice(
        denied
          ? "Microphone permission was denied. Allow microphone access in site settings, then try again."
          : error.name === "NotFoundError"
            ? "No microphone was found on this device."
            : `Could not start microphone: ${error.message}`,
        "error"
      );
      return;
    }

    const chunks = [];
    const recorder = new MediaRecorder(stream);
    imgState.recorder = recorder;
    recorder.addEventListener("dataavailable", (e) => {
      if (e.data.size) chunks.push(e.data);
    });
    recorder.addEventListener("stop", async () => {
      clearTimeout(timer);
      stream.getTracks().forEach((t) => t.stop());
      imgState.recorder = null;
      ui.record.classList.remove("recording");
      ui.record.textContent = "● Record query";
      ui.recordInfo.textContent = "Transcribing and searching…";

      const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
      const form = new FormData();
      form.append("audio", blob, "query.webm");
      form.append("top_k", ui.topK.value);
      form.append("min_score", String(currentMinScore()));
      try {
        await withInterval((interval) => {
          appendInterval(form, interval);
          clearRefChip();
          return runSearch(
            "/api/images/search/voice",
            { method: "POST", body: form },
            "Transcribing and searching corpus…",
            (out) => { imgState.lastTextQuery = out.query; }
          );
        });
      } finally {
        ui.recordInfo.textContent = "Say what you want to find in the images.";
      }
    });

    recorder.start();
    const timer = setTimeout(() => recorder.state === "recording" && recorder.stop(), MAX_RECORD_MS);
    ui.record.classList.add("recording");
    ui.record.textContent = "■ Stop recording";
    ui.recordInfo.textContent = "Listening… speak, then press stop.";
  }

  ui.record.addEventListener("click", toggleVoiceSearch);

  /* ---------- native <dialog> lightbox ---------- */

  function openLightbox(item, score) {
    imgState.lightboxImage = item;
    ui.lbTitle.textContent = item.name;
    const scorePart = score != null ? ` · similarity ${score.toFixed(3)}` : "";
    ui.lbMeta.textContent = `${item.rel_path} · ${item.width}×${item.height} · ${item.size_kb} KB${scorePart}`;
    ui.lbImg.src = item.url;
    ui.lbImg.alt = item.name;
    ui.lbOpen.href = item.url;
    if (typeof ui.lightbox.showModal === "function") {
      ui.lightbox.showModal();
    } else {
      ui.lightbox.setAttribute("open", "");
    }
  }

  function closeLightbox() {
    if (typeof ui.lightbox.close === "function") {
      ui.lightbox.close();
    } else {
      ui.lightbox.removeAttribute("open");
    }
  }

  ui.lbClose.addEventListener("click", closeLightbox);
  ui.lightbox.addEventListener("click", (e) => {
    if (e.target === ui.lightbox) closeLightbox(); // light-dismiss on backdrop click
  });
  ui.lbSimilar.addEventListener("click", () => {
    const item = imgState.lightboxImage;
    closeLightbox();
    if (item) runSimilarSearch(item);
  });
})();
