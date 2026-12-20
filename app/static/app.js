// Video Moment Search — browser side (PLAN §12). Plain JavaScript, no build step.
// Every request uses a RELATIVE url ("api/...") so the page works behind any proxy path.
"use strict";

const MAX_BYTES = 100 * 1024 * 1024;   // same limit as the server (the server checks again)
const POLL_MS = 500;

const $ = (id) => document.getElementById(id);
const video = $("video");
const statusLine = $("status");
const progressBar = $("progress");
const queryBox = $("query");
const methodBox = $("method");
const modeBox = $("mode");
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
let askable = { sounds: [], actions: [] };   // calibrated classes, for the "You can ask about" line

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
  statusLine.classList.toggle("busy", value !== null);
  if (value !== null) progressBar.value = value;
}

function setSearchEnabled(on) {
  queryBox.disabled = methodBox.disabled = modeBox.disabled = searchButton.disabled = !on;
  for (const b of document.querySelectorAll(".seg")) b.disabled = !on;
}

const PLACEHOLDER = "Results appear here, best first. Click one to jump to it.";

function showMessage(text) {
  const p = document.createElement("p");
  p.className = "message";
  p.textContent = text;
  resultsBox.replaceChildren(p);
  return p;
}

const fmt = (t) => Number(t).toFixed(2);
// Time as m:ss.ss (e.g. 0:38.12), for the moments list.
const clock = (t) => { const v = Math.max(0, Number(t)); const m = Math.floor(v / 60);
  return `${m}:${(v - 60 * m).toFixed(2).padStart(5, "0")}`; };
function el(tag, className, text) {
  const e = document.createElement(tag);
  if (className) e.className = className;
  if (text !== undefined) e.textContent = text;
  return e;
}
const display = (label) => displayNames[label] || label;

// ---------- start-up: vocabulary hint and sample list ----------

async function loadVocabulary() {
  const r = await api("api/vocabulary");
  if (!r.ok) return;
  const all = [...r.body.sounds, ...r.body.actions];
  for (const c of all) displayNames[c.label] = c.display;
  // Only calibrated classes give reliable results, so only they are offered (T09).
  const names = (list) => list.filter((c) => c.calibrated).map((c) => c.display).join(", ") || "none";
  const others = all.filter((c) => !c.calibrated).map((c) => c.display);
  askable = { sounds: names(r.body.sounds), actions: names(r.body.actions) };
  $("vocab").textContent = "Type any sound (e.g. jet engine) or switch to picture. "
    + "Timing questions use the calibrated classes — sounds: " + names(r.body.sounds)
    + " · actions: " + names(r.body.actions) + ", e.g. “gunshot while the door closes”.";
  exampleQuery = r.body.example_query;      // the box keeps its own placeholder (free text, T21)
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
  resultsBox.replaceChildren(paragraph(PLACEHOLDER, "message muted"));
  queryBox.value = "";
  setSearchEnabled(false);
  setProgress(null);
  setNotes([]);
  $("answer-key").hidden = true;
  $("answer-key").replaceChildren();
  Timeline.clear();
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
  return generation;
}

function setNotes(notes) {             // conversion notes from the server, shown under the status line
  $("notes").textContent = (notes || []).join(" ");
}

function waitForMetadata() {           // resolves with the duration (NaN if the browser cannot read it)
  return new Promise((resolve) => {
    video.addEventListener("loadedmetadata", () => resolve(video.duration), { once: true });
    video.addEventListener("error", () => resolve(NaN), { once: true });
    setTimeout(() => resolve(NaN), 5000);   // some formats never fire either event
  });
}

// Plays a Blob in the player (always from a local object URL, so seeking always works).
function showBlob(blob) {
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(blob);
  video.src = objectUrl;
  $("screen-empty").hidden = true;
}

// Shows the clip from a LOCAL object URL (seeking then works even if the server or tunnel
// does not support HTTP range requests). Any format is sent to the server, which converts it
// and trims it to 60 s (T18), so only the size is checked here.
// Returns false if the clip was rejected or the user has moved on to another clip.
async function previewAndCheck(file, gen) {
  if (file.size > MAX_BYTES) { setStatus("File is larger than 100 MiB.", true); return false; }
  const metadata = waitForMetadata();
  showBlob(file);
  await metadata;                      // the browser may not play every format: that is fine
  return gen === generation;
}

// Common ending of both flows: {video_id, state} from the server -> ready or polling.
function afterSubmit(r, gen, what) {
  if (gen !== generation) return;
  if (!r.ok) {
    setProgress(null);
    return setStatus((r.body && r.body.error) || `${what} failed (${r.status}).`, true);
  }
  videoId = r.body.video_id;
  pollStatus(gen, 0);                  // ask at once: the status also carries conversion notes (T18)
}

// After a conversion, play the converted MP4 the server analysed (e.g. HEVC .mov in Chrome).
async function playConverted(id, gen) {
  const response = await fetch(`api/videos/${id}/file`).catch(() => null);
  if (gen !== generation || !response || !response.ok) return;
  const blob = await response.blob();
  if (gen !== generation) return;
  showBlob(blob);
}

async function handleFile(file) {
  const gen = startNewClip();
  if (!(await previewAndCheck(file, gen))) return;
  setStatus("Uploading…");
  setProgress(0);
  afterSubmit(await uploadFile(file, gen), gen, "Upload");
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

function pollStatus(gen, delay = POLL_MS) {
  pollTimer = setTimeout(async () => {
    const r = await api(`api/videos/${videoId}/status`);
    if (gen !== generation) return;
    if (!r.ok) return setStatus((r.body && r.body.error) || "Lost track of the analysis.", true);
    const s = r.body;
    setNotes(s.notes);
    if (s.state === "ready") return onReady(s, gen);
    if (s.state === "error") { setProgress(null); return setStatus(s.error || "Analysis failed.", true); }
    const what = s.stage === "converting" ? "Converting the video…" : `Analysing… ${s.stage}`;
    setStatus(`${what} (${Math.round(s.progress * 100)}%)`);
    setProgress(s.progress);
    pollStatus(gen);
  }, delay);
}

function onReady(s, gen) {
  if (s.converted) playConverted(videoId, gen);   // the browser may not play the original (e.g. HEVC .mov)
  setProgress(null);
  setStatus("Ready. Type what you are looking for, or pick an example.");
  setSearchEnabled(true);
  queryBox.focus();
}

// ---------- searching ----------

async function runSearch() {
  const text = queryBox.value.trim() || exampleQuery;   // empty box: run the example
  if (!videoId || !text) return;
  queryBox.value = text;
  const gen = generation;
  showMessage("Searching…");
  const r = await api(`api/videos/${videoId}/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query: text, method: methodBox.value, mode: modeBox.value }),
  });
  if (gen !== generation) return;
  if (!r.ok) return showMessage((r.body && r.body.error) || `Search failed (${r.status}).`);
  const n = r.body.supported ? r.body.results.filter((x) => x.strength !== "weak").length : 0;
  setStatus(n ? `Found ${n} moment${n > 1 ? "s" : ""} for “${text}”. Click one to jump there.`
              : `Searched for “${text}”.`);
  renderResults(r.body);
}

function paragraph(text, className = "message") {
  const p = document.createElement("p");
  p.className = className;
  p.textContent = text;
  return p;
}

// One plain sentence that says why a result was (or was not) returned.
function explanation(response, result) {
  const sound = display(response.query.sound), action = display(response.query.action);
  if (!result) return `No ${sound} was found overlapping a detected ${action} in this clip.`;
  const s = result.sound, a = result.action;
  return `The ${sound} at ${fmt(s.start)}–${fmt(s.end)} s happens while the ${action} is detected `
    + `(${fmt(a.start)}–${fmt(a.end)} s), so it is returned.`;
}

// Free-text search (T21): ranked list, Prev / Next, automatic jump (paused) to result 1.
function describeQuery(q) {
  if (q.sound && q.picture) return `${q.sound} while ${q.picture}`;
  return q.sound || q.picture || q.text;
}

function momentButton(rank, start, end, metaNodes, extraClass = "") {
  const button = el("button", "moment" + extraClass);
  button.type = "button";
  const time = el("span", "moment-time");
  time.append(clock(start), el("span", "to", "–"), clock(end));
  const meta = el("span", "moment-meta");
  meta.append(...metaNodes);
  button.append(el("span", "moment-rank", String(rank)), time, meta);
  return button;
}

function meter(value) {
  const m = el("span", "meter");
  const fill = el("b");
  fill.style.width = `${Math.round(Math.max(0, Math.min(1, value)) * 100)}%`;
  m.title = `confidence ${Number(value).toFixed(2)}`;
  m.append(fill);
  return m;
}

function renderFree(response) {
  const results = response.results;
  const name = describeQuery(response.query);
  const strong = results.filter((r) => r.strength !== "weak");
  const kind = response.kind === "both" ? "sound + picture" : response.kind;
  const nodes = [];
  if (results.length === 0) {
    const v = el("p", "verdict");
    v.append(el("strong", "", "No match found"), `Nothing in this video sounds or looks enough like “${name}”.`);
    return resultsBox.replaceChildren(v);
  }
  if (response.message) {
    const v = el("p", "verdict");
    v.append(el("strong", "", "No clear match"), "These are the closest moments, shown for comparison.");
    nodes.push(v);
  }
  let current = -1;
  const select = (i, play) => {
    current = (i + results.length) % results.length;
    buttons.forEach((b, j) => b.classList.toggle("active", j === current));
    video.currentTime = results[current].start;       // the unrounded number from the JSON
    if (play) video.play(); else video.pause();
  };
  const buttons = results.map((r, i) => {
    const kindTag = el("span", `kind kind-${response.kind === "picture" ? "picture" : "sound"}`, kind);
    const button = momentButton(i + 1, r.start, r.end,
      [kindTag, el("span", "what", name), meter(r.confidence), el("span", `badge badge-${r.strength}`, r.strength)],
      r.strength === "weak" ? " weak" : "");
    button.addEventListener("click", () => select(i, true));
    return button;
  });
  nodes.push(...buttons);
  if (results.length > 1) {
    const stepper = el("div", "stepper");
    const step = (label, delta) => {
      const b = el("button", "", label);
      b.type = "button";
      b.addEventListener("click", () => select(current + delta, true));
      return b;
    };
    stepper.append(step("Previous", -1), step("Next", 1));
    nodes.push(stepper);
  }
  if (strong.length > 0 && response.kind === "both" && strong[0].sound && strong[0].action) {
    nodes.push(paragraph(`The sound "${response.query.sound}" at ${fmt(strong[0].sound.start)}–${fmt(strong[0].sound.end)} s `
      + `overlaps the picture "${response.query.picture}" (${fmt(strong[0].action.start)}–${fmt(strong[0].action.end)} s).`,
      "message explain"));
  }
  resultsBox.replaceChildren(...nodes);
  select(0, false);                    // jump to result 1 automatically, paused
}

function renderResults(response) {
  Timeline.show(response.supported ? response.timeline : null, response.supported ? response.results : []);
  if (response.supported && response.mode === "free") return renderFree(response);
  if (!response.supported) {
    const p = showMessage(response.message);
    const ask = paragraph(`You can ask about — sounds: ${askable.sounds} · actions: ${askable.actions}. Example: `);
    const link = document.createElement("a");
    link.href = "#";
    link.textContent = response.example;
    link.addEventListener("click", (e) => { e.preventDefault(); queryBox.value = response.example; queryBox.focus(); });
    ask.append(link);
    p.after(ask);
    return;
  }
  if (response.results.length === 0) {
    const v = el("p", "verdict");
    v.append(el("strong", "", "No match found"), explanation(response, null));
    resultsBox.replaceChildren(v);
    return;
  }
  const explain = paragraph("", "message explain");
  const buttons = response.results.map((r, i) => {
    const s = r.sound, a = r.action;
    const pair = el("span", "pair");
    const row = (cls, label, iv) => { const line = el("span"); line.append(el("span", `kind ${cls}`, label),
      `${clock(iv.start)}–${clock(iv.end)}`); return line; };
    pair.append(row("kind-sound", display(s.label), s), row("kind-picture", display(a.label), a));
    const button = momentButton(i + 1, s.start, s.end, [pair]);
    button.select = (play) => {
      for (const b of buttons) b.classList.toggle("active", b === button);
      explain.textContent = explanation(response, r);
      video.currentTime = s.start;     // the unrounded number from the JSON, not the label text
      if (play) video.play(); else video.pause();
    };
    button.addEventListener("click", () => button.select(true));
    return button;
  });
  resultsBox.replaceChildren(...buttons, explain);
  buttons[0].select(false);            // jump to the first result automatically, paused
}

// ---------- answer key for sample clips ----------

async function showAnswerKey(name, gen) {
  const r = await api(`api/samples/${encodeURIComponent(name)}/truth`);
  if (gen !== generation || !r.ok || !r.body.available) return;
  const box = $("answer-key");
  const rows = [];                          // [start, end, label]: every time is a link that seeks the player there
  for (const s of r.body.sounds) rows.push([s.start, s.end, s.display]);
  for (const iv of r.body.door_closing) rows.push([iv.start, iv.end, "door closes"]);
  for (const iv of r.body.door_opening) rows.push([iv.start, iv.end, "door opens"]);
  rows.sort((p, q) => p[0] - q[0]);
  const list = el("ul", "ak-list");
  for (const [start, end, label] of rows) {
    const link = el("a", "", `${clock(start)}–${clock(end)}`);
    link.href = "#";
    link.addEventListener("click", (e) => { e.preventDefault(); video.currentTime = start; video.pause(); });
    const li = el("li");
    li.append(link, el("span", "", label));
    list.append(li);
  }
  box.replaceChildren(el("span", "ak-title", "What is really in this clip (answer key)"), list);
  box.hidden = false;
  Timeline.setTruth(r.body);            // grey answer-key bars on the timeline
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
  // Preview locally as before, but do NOT upload the bytes back: the server already has the file.
  if (!(await previewAndCheck(new File([blob], name, { type: "video/mp4" }), gen))) return;
  setStatus("Analysing sample…");
  showAnswerKey(name, gen);            // only for samples: uploads have no ground truth
  afterSubmit(await api(`api/samples/${encodeURIComponent(name)}/index`, { method: "POST" }), gen, "Analysis");
});

searchButton.addEventListener("click", runSearch);
// Timeline: the playhead follows the video, and a click on the timeline seeks there.
Timeline.onSeek = (t) => { video.currentTime = t; };
for (const name of ["timeupdate", "seeked", "loadedmetadata"]) {
  video.addEventListener(name, () => Timeline.setTime(video.currentTime));
}
video.addEventListener("play", function follow() {           // smooth playhead while playing
  if (video.paused || video.ended) return;
  Timeline.setTime(video.currentTime);
  requestAnimationFrame(follow);
});
// Example chips: fill the box, and search right away when a clip is ready.
for (const chip of document.querySelectorAll(".chip")) {
  chip.addEventListener("click", () => {
    queryBox.value = chip.textContent;
    if (!searchButton.disabled) runSearch();
  });
}
queryBox.addEventListener("keydown", (e) => { if (e.key === "Enter") runSearch(); });
// Search-in control (Auto / Sound / Picture) drives the hidden #mode select the search request reads.
for (const seg of document.querySelectorAll(".seg")) {
  seg.addEventListener("click", () => {
    modeBox.value = seg.dataset.mode;
    for (const b of document.querySelectorAll(".seg")) {
      b.classList.toggle("active", b === seg);
      b.setAttribute("aria-checked", String(b === seg));
    }
    if (queryBox.value.trim() && !searchButton.disabled) runSearch();
  });
}

loadVocabulary();
loadSamples();
