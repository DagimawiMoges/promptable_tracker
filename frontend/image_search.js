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

  const imgState = {
    mode: "video",
    tab: "text",
    status: null,          // last GET /api/images/status
    searchResult: null,    // last ImageSearchOut or null when browsing full corpus
    refPreviewUrl: null,   // object URL or thumb URL shown in refChip
    queryFile: null,       // File selected in Image tab
    queryPreviewUrl: null, // object URL for queryFile preview
    lastTextQuery: null,
    recorder: null,
    lightboxImage: null,
    busyCount: 0,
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

  /* ---------- corpus status & rendering ---------- */

  async function refreshStatus() {
    try {
      const s = await requestJson("/api/images/status", {}, "Loading image corpus…");
      imgState.status = s;
      renderStatus();
      if (!imgState.searchResult) renderGallery();
    } catch (error) {
      showNotice(error.message, "error");
    }
  }

  function renderStatus() {
    const s = imgState.status;
    if (!s) return;

    ui.model.textContent = s.model + (s.model_loaded ? " (loaded)" : " (lazy)");
    const dimText = s.embedding_dim ? ` · ${s.embedding_dim}-d` : "";
    ui.count.textContent = `${s.indexed_count} image${s.indexed_count === 1 ? "" : "s"}${dimText}`;
    ui.pending.textContent = s.pending_count > 0 ? `${s.pending_count} unindexed` : "0";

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

  function makeCard(item, rank, score) {
    const card = document.createElement("article");
    card.className = "img-card";

    const thumbWrap = document.createElement("div");
    thumbWrap.className = "img-thumb-wrap";
    thumbWrap.setAttribute("role", "button");
    thumbWrap.tabIndex = 0;
    thumbWrap.title = `${item.rel_path} (${item.width}×${item.height})`;

    const img = document.createElement("img");
    img.src = item.thumb_url;
    img.alt = item.name;
    img.loading = "lazy";
    img.decoding = "async";
    thumbWrap.append(img);

    if (score != null) {
      const badge = document.createElement("span");
      badge.className = "img-score-badge";
      badge.textContent = `#${rank} · ${score.toFixed(3)}`;
      thumbWrap.append(badge);
    }

    const srcBadge = document.createElement("span");
    srcBadge.className = "img-source-badge";
    srcBadge.textContent = item.source === "folder" ? "folder" : "upload";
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
    dims.textContent = `${item.width}×${item.height}`;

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

  function renderGallery() {
    const s = imgState.status;
    const result = imgState.searchResult;
    ui.grid.replaceChildren();

    if (result) {
      ui.showAll.hidden = false;
      const modeLabel = result.mode === "voice" ? "Voice" : result.mode === "image" ? "Similar to" : "Query";
      ui.resultsTitle.textContent = `${modeLabel}: “${result.query || ""}”`;
      ui.resultsMeta.textContent =
        `${result.hits.length} match${result.hits.length === 1 ? "" : "es"} out of ${result.indexed_count} indexed ` +
        `(${result.elapsed_seconds.toFixed(2)}s)`;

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
        ui.placeholderText.textContent =
          "No corpus images matched above the current Min similarity. Lower Min similarity or try another query.";
        ui.placeholderIndex.hidden = true;
        return;
      }

      ui.placeholder.hidden = true;
      ui.grid.hidden = false;
      result.hits.forEach((hit, idx) => ui.grid.append(makeCard(hit.image, idx + 1, hit.score)));
      return;
    }

    // Browsing all indexed corpus images
    ui.showAll.hidden = true;
    clearRefChip();
    ui.searchFacts.hidden = true;

    const images = (s && s.images) || [];
    ui.resultsTitle.textContent = "Image corpus";
    ui.resultsMeta.textContent = images.length
      ? `${images.length} indexed image${images.length === 1 ? "" : "s"} · click any image to inspect or find similar`
      : s && s.pending_count > 0
        ? `${s.pending_count} image(s) waiting to be indexed`
        : "No images indexed yet";

    if (!images.length) {
      ui.grid.hidden = true;
      ui.placeholder.hidden = false;
      ui.placeholderText.textContent =
        s && s.pending_count > 0
          ? `${s.pending_count} image(s) found on the server. Click below to compute EmbeddingGemma vectors.`
          : "Upload images (or drop them here) to create embeddings and search your corpus.";
      ui.placeholderIndex.hidden = !(s && s.available && s.pending_count > 0);
      return;
    }

    ui.placeholder.hidden = true;
    ui.grid.hidden = false;
    images.forEach((item) => ui.grid.append(makeCard(item, null, null)));
  }

  ui.showAll.addEventListener("click", () => {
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

  async function runTextSearch(query) {
    hideNotice();
    imgState.lastTextQuery = query;
    clearRefChip();
    try {
      const out = await postJson(
        "/api/images/search/text",
        { query, top_k: Number(ui.topK.value), min_score: currentMinScore() },
        "Searching image corpus…"
      );
      imgState.searchResult = out;
      renderGallery();
    } catch (error) {
      showNotice(error.message, "error");
    }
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
    form.append("file", imgState.queryFile, imgState.queryFile.name);
    form.append("top_k", ui.topK.value);
    form.append("min_score", String(currentMinScore()));
    try {
      const out = await requestJson(
        "/api/images/search/image",
        { method: "POST", body: form },
        "Searching similar images…"
      );
      imgState.searchResult = out;
      setRefChip(URL.createObjectURL(imgState.queryFile), imgState.queryFile.name);
      renderGallery();
    } catch (error) {
      showNotice(error.message, "error");
    }
  });

  async function runSimilarSearch(item) {
    hideNotice();
    imgState.lastTextQuery = null;
    try {
      const out = await postJson(
        `/api/images/search/similar/${item.image_id}`,
        { top_k: Number(ui.topK.value), min_score: currentMinScore() },
        `Finding images similar to ${item.name}…`
      );
      imgState.searchResult = out;
      setRefChip(item.thumb_url, item.name);
      renderGallery();
    } catch (error) {
      showNotice(error.message, "error");
    }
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
        clearRefChip();
        const out = await requestJson(
          "/api/images/search/voice",
          { method: "POST", body: form },
          "Transcribing and searching corpus…"
        );
        imgState.searchResult = out;
        imgState.lastTextQuery = out.query;
        renderGallery();
      } catch (error) {
        showNotice(error.message, "error");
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
