"use strict";

/* ─── State ────────────────────────────────────────────── */
const state = {
  imageFile:  null,
  audioFile:  null,
  genres:     [],
  selectedGenre: null,
  analyzedBpm: null,
  jobId: null,
  ws: null,
};

/* ─── Genre icons ───────────────────────────────────────── */
const GENRE_ICONS = {
  trap_rap:         "🧊",
  boom_bap_rap:     "🔊",
  uptempo_club_rap: "💃",
  double_time_rap:  "⚡",
  motivational_rap: "💪",
  rage_rap:         "🔥",
  rnb_male:         "🎤",
  rnb_female:       "🎶",
  blues_male:       "🎸",
  blues_female:     "🌙",
};

/* ─── DOM refs ──────────────────────────────────────────── */
const $ = id => document.getElementById(id);

const dropImage     = $("drop-image");
const dropAudio     = $("drop-audio");
const inputImage    = $("input-image");
const inputAudio    = $("input-audio");
const previewImage  = $("preview-image");
const previewImg    = $("preview-img");
const clearImage    = $("clear-image");
const clearAudio    = $("clear-audio");
const audioInfo     = $("audio-info");
const audioName     = $("audio-name");
const bpmDisplay    = $("bpm-display");
const bpmConf       = $("bpm-conf");
const durDisplay    = $("dur-display");
const overrideBpm   = $("override-bpm");
const genreGrid     = $("genre-grid");
const genSummary    = $("gen-summary");
const btnGenerate   = $("btn-generate");

const stepProgress  = $("step-progress");
const progressStatus = $("progress-status");
const progressBar   = $("progress-bar");
const progressDetail = $("progress-detail");
const clipCounter   = $("clip-counter");

const stepResult    = $("step-result");
const resultVideo   = $("result-video");
const btnDownload   = $("btn-download");
const btnRestart    = $("btn-restart");

/* ─── Init ──────────────────────────────────────────────── */
window.addEventListener("DOMContentLoaded", () => {
  fetchGenres();
  wireDropZone(dropImage, inputImage, handleImageFile);
  wireDropZone(dropAudio, inputAudio, handleAudioFile);
  clearImage.addEventListener("click", e => { e.stopPropagation(); clearArtist(); });
  clearAudio.addEventListener("click", e => { e.stopPropagation(); clearSong(); });
  btnGenerate.addEventListener("click", startGeneration);
  btnRestart.addEventListener("click", restart);
});

/* ─── Fetch genres ──────────────────────────────────────── */
async function fetchGenres() {
  try {
    const res = await fetch("/api/genres");
    state.genres = await res.json();
    renderGenres();
  } catch (e) {
    console.error("Failed to load genres:", e);
  }
}

function renderGenres() {
  genreGrid.innerHTML = "";
  state.genres.forEach(g => {
    const btn = document.createElement("button");
    btn.className = "genre-btn";
    btn.dataset.id = g.id;
    btn.innerHTML = `
      <span class="genre-icon">${GENRE_ICONS[g.id] || "🎵"}</span>
      <span class="genre-label">${g.label}</span>
      <span class="genre-bpm">${g.bpm_range[0]}–${g.bpm_range[1]} BPM</span>
      <span class="genre-intensity intensity-${g.intensity}">${g.intensity}</span>
    `;
    btn.addEventListener("click", () => selectGenre(g));
    genreGrid.appendChild(btn);
  });
}

function selectGenre(g) {
  state.selectedGenre = g;
  document.querySelectorAll(".genre-btn").forEach(b => {
    b.classList.toggle("selected", b.dataset.id === g.id);
  });
  updateSummary();
  checkReady();
}

/* ─── Drop zone wiring ──────────────────────────────────── */
function wireDropZone(zone, input, handler) {
  zone.addEventListener("click", () => input.click());
  zone.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") input.click(); });
  input.addEventListener("change", () => { if (input.files[0]) handler(input.files[0]); });
  zone.addEventListener("dragover", e => { e.preventDefault(); zone.classList.add("drag-over"); });
  zone.addEventListener("dragleave",  () => zone.classList.remove("drag-over"));
  zone.addEventListener("drop", e => {
    e.preventDefault();
    zone.classList.remove("drag-over");
    const f = e.dataTransfer.files[0];
    if (f) handler(f);
  });
}

/* ─── Handle image file ─────────────────────────────────── */
function handleImageFile(file) {
  if (!file.type.startsWith("image/")) {
    alert("Please drop an image file (JPG, PNG, WEBP).");
    return;
  }
  state.imageFile = file;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  previewImage.hidden = false;
  dropImage.classList.add("has-file");
  checkReady();
}

function clearArtist() {
  state.imageFile = null;
  previewImage.hidden = true;
  previewImg.src = "";
  dropImage.classList.remove("has-file");
  inputImage.value = "";
  checkReady();
}

/* ─── Handle audio file ─────────────────────────────────── */
async function handleAudioFile(file) {
  const ACCEPTED = ["audio/mpeg","audio/mp3","audio/wav","audio/flac","audio/x-flac",
                    "audio/aac","audio/m4a","audio/x-m4a","audio/ogg"];
  if (!ACCEPTED.some(t => file.type.startsWith("audio/")) && !file.name.match(/\.(mp3|wav|flac|m4a|ogg|aac)$/i)) {
    alert("Please drop an audio file (MP3, WAV, FLAC, M4A, OGG).");
    return;
  }
  state.audioFile = file;
  audioName.textContent = file.name;
  bpmDisplay.textContent = "…";
  bpmConf.textContent   = "";
  durDisplay.textContent = "…";
  audioInfo.hidden = false;
  dropAudio.classList.add("has-file");

  // Auto-analyze BPM
  try {
    const form = new FormData();
    form.append("audio", file);
    const res = await fetch("/api/analyze", { method: "POST", body: form });
    if (res.ok) {
      const data = await res.json();
      state.analyzedBpm = data.bpm;
      bpmDisplay.textContent = data.bpm.toFixed(1);
      bpmConf.textContent = `(${Math.round(data.bpm_confidence * 100)}% confidence)`;
      durDisplay.textContent = formatDuration(data.duration);
      updateSummary();
    }
  } catch (e) {
    bpmDisplay.textContent = "—";
    console.error("BPM analysis failed:", e);
  }
  checkReady();
}

function clearSong() {
  state.audioFile = null;
  state.analyzedBpm = null;
  audioInfo.hidden = true;
  audioName.textContent = "";
  bpmDisplay.textContent = "—";
  dropAudio.classList.remove("has-file");
  inputAudio.value = "";
  updateSummary();
  checkReady();
}

/* ─── Summary ───────────────────────────────────────────── */
function updateSummary() {
  if (!state.audioFile || !state.selectedGenre) {
    genSummary.textContent = "Select a song type above to see clip estimates.";
    return;
  }
  const bpm = parseFloat(overrideBpm.value) || state.analyzedBpm || "?";
  const clipSecs = 4;
  // We'd need duration from analysis; estimate from file size or show rough estimate
  const dur = state.analyzedBpm ? "analysed" : "unknown";
  genSummary.innerHTML = `
    <strong>${state.selectedGenre.label}</strong> ·
    BPM: <strong>${typeof bpm === "number" ? bpm.toFixed(1) : bpm}</strong> ·
    Model: <strong>Nano Banana Pro 2</strong> ·
    Clips: <strong>~4 s each</strong>, assembled into full music video
  `;
}

/* ─── Ready check ───────────────────────────────────────── */
function checkReady() {
  btnGenerate.disabled = !(state.imageFile && state.audioFile && state.selectedGenre);
}

/* ─── Start generation ──────────────────────────────────── */
async function startGeneration() {
  if (!state.imageFile || !state.audioFile || !state.selectedGenre) return;

  // Show progress section
  stepProgress.hidden = false;
  stepProgress.scrollIntoView({ behavior: "smooth" });
  btnGenerate.disabled = true;
  progressBar.style.width = "0%";
  progressStatus.textContent = "Submitting job…";
  progressDetail.textContent = "";
  clipCounter.textContent = "";

  const form = new FormData();
  form.append("image", state.imageFile);
  form.append("audio", state.audioFile);
  form.append("song_type", state.selectedGenre.id);
  const bpmOverride = overrideBpm.value;
  if (bpmOverride) form.append("override_bpm", bpmOverride);

  try {
    const res = await fetch("/api/generate", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Server error");
    }
    const { job_id } = await res.json();
    state.jobId = job_id;
    connectWebSocket(job_id);
  } catch (e) {
    progressStatus.textContent = `❌ Error: ${e.message}`;
    btnGenerate.disabled = false;
  }
}

/* ─── WebSocket progress ────────────────────────────────── */
function connectWebSocket(jobId) {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/${jobId}`);
  state.ws = ws;

  ws.onmessage = e => {
    const data = JSON.parse(e.data);
    if (data.ping) return;
    handleJobUpdate(data);
  };
  ws.onerror = () => pollFallback(jobId);
  ws.onclose = () => { state.ws = null; };
}

function pollFallback(jobId) {
  const interval = setInterval(async () => {
    try {
      const res = await fetch(`/api/jobs/${jobId}`);
      const data = await res.json();
      handleJobUpdate(data);
      if (data.status === "done" || data.status === "failed") {
        clearInterval(interval);
      }
    } catch (e) {
      console.error("Poll failed:", e);
    }
  }, 3000);
}

function handleJobUpdate(data) {
  const pct = data.progress || 0;
  progressBar.style.width = `${pct}%`;

  const statusLabels = {
    queued:      "⏳ Queued…",
    analyzing:   "🎵 Analyzing audio…",
    segmenting:  "✂️  Segmenting into clips…",
    prompting:   "✍️  Building lip-sync prompts…",
    generating:  "🎬 Generating clips with Nano Banana Pro 2…",
    assembling:  "🔧 Assembling final video…",
    done:        "✅ Done!",
    failed:      "❌ Failed",
  };
  progressStatus.textContent = statusLabels[data.status] || data.status;

  if (data.bpm) progressDetail.textContent = `Detected BPM: ${data.bpm}`;
  if (data.total_clips && data.done_clips !== undefined) {
    clipCounter.textContent = `Clips: ${data.done_clips} / ${data.total_clips} generated`;
  }
  if (data.message) progressDetail.textContent = data.message;

  if (data.status === "done") {
    if (state.ws) { state.ws.close(); state.ws = null; }
    showResult(data);
  }
  if (data.status === "failed") {
    if (state.ws) { state.ws.close(); state.ws = null; }
    progressStatus.textContent = `❌ Failed: ${data.error || "Unknown error"}`;
    btnGenerate.disabled = false;
  }
}

/* ─── Result ────────────────────────────────────────────── */
function showResult(data) {
  const downloadUrl = `/api/jobs/${state.jobId}/download`;
  resultVideo.src = downloadUrl;
  btnDownload.href = downloadUrl;
  stepResult.hidden = false;
  stepResult.scrollIntoView({ behavior: "smooth" });
}

/* ─── Restart ───────────────────────────────────────────── */
function restart() {
  state.imageFile = null;
  state.audioFile = null;
  state.selectedGenre = null;
  state.analyzedBpm = null;
  state.jobId = null;
  if (state.ws) { state.ws.close(); state.ws = null; }

  clearArtist();
  clearSong();
  document.querySelectorAll(".genre-btn").forEach(b => b.classList.remove("selected"));
  overrideBpm.value = "";
  stepProgress.hidden = true;
  stepResult.hidden = true;
  resultVideo.src = "";
  genSummary.textContent = "Select a song type above to see clip estimates.";
  checkReady();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

/* ─── Utilities ─────────────────────────────────────────── */
function formatDuration(secs) {
  const m = Math.floor(secs / 60);
  const s = Math.round(secs % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}
