// Video Moment Search — browser side (PLAN §12). Plain JavaScript, no build step.
// Every request uses a RELATIVE url ("api/...") so the page works behind any proxy path.
"use strict";

const MAX_BYTES = 100 * 1024 * 1024;   // same limits as the server (the server checks again)
const MAX_SECONDS = 60;
const POLL_MS = 500;

const $ = (id) => document.getElementById(id);
const video = $("video");
const statusLine = $("status");
const progressBar = $("progress");
const queryBox = $("query");
const methodBox = $("method");
const searchButton = $("search-button");
const resultsBox = $("results");

// "Generation token": increases on every new clip. Each async step remembers the value it
// started with and throws its answer away if the user has picked another clip since then,
// so an old upload, poll or search can never change the page (or move the player).
let generation = 0;
let videoId = null;
let objectUrl = null;
let pollTimer = null;
let displayNames = {};                 // "gunshot" -> "gunshot", "door_closing" -> "door closing"
let exampleQuery = "";

// ---------- small helpers ----------

async function api(path, options) {
  try {
    const response = await fetch(path, options);
    let body = null;
    try { body = await response.json(); } catch (e) { body = null; }
    return { ok: response.ok, status: response.status, body };
  } catch (e) {
    return { ok: false, status: 0, body: { error: "Could not reach the server." } };
  }
}

function setStatus(text, isError = false) {
  statusLine.textContent = text;
  statusLine.classList.toggle("error", isError);
}

function setProgress(value) {          // value in 0..1, or null to hide the bar
  progressBar.hidden = value === null;
  if (value !== null) progressBar.value = value;
}

function setSearchEnabled(on) {
  queryBox.disabled = methodBox.disabled = searchButton.disabled = !on;
}

function showMessage(text) {
  const p = document.createElement("p");
  p.className = "message";
  p.textContent = text;
  resultsBox.replaceChildren(p);
  return p;
}

const fmt = (t) => Number(t).toFixed(2);
const display = (label) => displayNames[label] || label;

// ---------- start-up: vocabulary hint and sample list ----------

async function loadVocabulary() {
  const r = await api("api/vocabulary");
  if (!r.ok) return;
  for (const c of [...r.body.sounds, ...r.body.actions]) displayNames[c.label] = c.display;
  $("vocab").textContent = "Sounds: " + r.body.sounds.map((c) => c.display).join(", ")
    + " · Actions: " + r.body.actions.map((c) => c.display).join(", ");
  exampleQuery = r.body.example_query;
  queryBox.placeholder = exampleQuery;
}

async function loadSamples() {
  const r = await api("api/samples");
  if (!r.ok || r.body.samples.length === 0) return;      // box stays hidden
  const select = $("sample-select");
  for (const s of r.body.samples) select.add(new Option(s.name, s.name));
  $("sample-box").hidden = false;
}

// ---------- choosing a clip ----------

function startNewClip() {
  generation += 1;
  clearTimeout(pollTimer);             // stop polling for the old clip
  pollTimer = null;
  videoId = null;
  resultsBox.replaceChildren();
  queryBox.value = "";
  setSearchEnabled(false);
  setProgress(null);
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
  return generation;
}

function waitForMetadata() {           // resolves with the duration (NaN if the browser cannot read it)
  return new Promise((resolve) => {
    video.addEventListener("loadedmetadata", () => resolve(video.duration), { once: true });
    video.addEventListener("error", () => resolve(NaN), { once: true });
  });
}

async function handleFile(file) {
  const gen = startNewClip();
  if (!file.name.toLowerCase().endsWith(".mp4")) return setStatus("Please upload an MP4 file.", true);
  if (file.size > MAX_BYTES) return setStatus("File is larger than 100 MiB.", true);
  objectUrl = URL.createObjectURL(file);               // preview at once, before uploading
  const metadata = waitForMetadata();
  video.src = objectUrl;
  const duration = await metadata;
  if (gen !== generation) return;
  if (duration > MAX_SECONDS + 0.001) return setStatus("Video is longer than 60 seconds.", true);
  setStatus("Uploading…");
  setProgress(0);
  const r = await uploadFile(file, gen);
  if (gen !== generation) return;
  if (!r.ok) {
    setProgress(null);
    return setStatus((r.body && r.body.error) || `Upload failed (${r.status}).`, true);
  }
  videoId = r.body.video_id;
  if (r.body.state === "ready") onReady();
  else pollStatus(gen);
}

function uploadFile(file, gen) {
  // XMLHttpRequest instead of fetch because it reports upload progress.
  return new Promise((resolve) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "api/videos");
    xhr.upload.onprogress = (e) => {
      if (gen === generation && e.lengthComputable) setProgress(e.loaded / e.total);
    };
    xhr.onload = () => {
      let body = null;
      try { body = JSON.parse(xhr.responseText); } catch (e) { body = null; }
      resolve({ ok: xhr.status >= 200 && xhr.status < 300, status: xhr.status, body });
    };
    xhr.onerror = () => resolve({ ok: false, status: 0, body: { error: "Upload failed (network error)." } });
    const form = new FormData();
    form.append("file", file, file.name);
    xhr.send(form);
  });
}

function pollStatus(gen) {
  pollTimer = setTimeout(async () => {
    const r = await api(`api/videos/${videoId}/status`);
    if (gen !== generation) return;
    if (!r.ok) return setStatus((r.body && r.body.error) || "Lost track of the analysis.", true);
    const s = r.body;
    if (s.state === "ready") return onReady();
    if (s.state === "error") { setProgress(null); return setStatus(s.error || "Analysis failed.", true); }
    setStatus(`Analysing… ${s.stage} (${Math.round(s.progress * 100)}%)`);
    setProgress(s.progress);
    pollStatus(gen);
  }, POLL_MS);
}

function onReady() {
  setProgress(null);
  setStatus("Ready. Type a query and press Search.");
  setSearchEnabled(true);
  queryBox.focus();
}

// ---------- searching ----------

async function runSearch() {
  const text = queryBox.value.trim() || exampleQuery;
  if (!videoId || !text) return;
  queryBox.value = text;
  const gen = generation;
  showMessage("Searching…");
  const r = await api(`api/videos/${videoId}/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query: text, method: methodBox.value }),
  });
  if (gen !== generation) return;
  if (!r.ok) return showMessage((r.body && r.body.error) || `Search failed (${r.status}).`);
  renderResults(r.body);
}

function renderResults(response) {
  if (!response.supported) {
    const p = showMessage(response.message + " Try: ");
    const link = document.createElement("a");
    link.href = "#";
    link.textContent = response.example;
    link.addEventListener("click", (e) => { e.preventDefault(); queryBox.value = response.example; queryBox.focus(); });
    p.append(link);
    return;
  }
  if (response.results.length === 0) return showMessage("No match found.");
  resultsBox.replaceChildren(...response.results.map((r) => {
    const s = r.sound, a = r.action;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "result";
    button.textContent = `${display(s.label)} ${fmt(s.start)}–${fmt(s.end)} s · `
      + `${display(a.label)} ${fmt(a.start)}–${fmt(a.end)} s (overlap ${fmt(r.overlap)} s)`;
    button.addEventListener("click", () => {
      video.currentTime = s.start;     // the unrounded number from the JSON, not the label text
      video.play();
    });
    return button;
  }));
}

// ---------- wiring ----------

$("file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  e.target.value = "";                 // allow choosing the same file again later
  if (file) handleFile(file);
});

$("sample-button").addEventListener("click", async () => {
  const name = $("sample-select").value;
  const gen = startNewClip();
  setStatus(`Loading sample ${name}…`);
  const response = await fetch(`api/samples/${encodeURIComponent(name)}`).catch(() => null);
  if (gen !== generation) return;
  if (!response || !response.ok) return setStatus("Could not load the sample.", true);
  const blob = await response.blob();
  if (gen !== generation) return;
  handleFile(new File([blob], name, { type: "video/mp4" }));   // exactly the local-file flow
});

searchButton.addEventListener("click", runSearch);
queryBox.addEventListener("keydown", (e) => { if (e.key === "Enter") runSearch(); });

loadVocabulary();
loadSamples();
