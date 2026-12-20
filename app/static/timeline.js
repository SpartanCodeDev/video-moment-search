// Timeline under the video (T19): shows WHY a search came out the way it did.
// For each lane (sound, action): the model's score over time (line, 0–1), the threshold (dashed),
// the detected events (coloured bars), the answer key for sample clips (grey bars), the returned
// matches (green shading) and a playhead that follows the video. Click anywhere to seek there.
// Plain canvas drawing, no libraries.
"use strict";

const Timeline = (() => {
  const canvas = document.getElementById("timeline");
  const box = document.getElementById("timeline-box");
  const ctx = canvas.getContext("2d");
  const PAD = { left: 132, right: 14, top: 10, bottom: 24 };
  const LANE_H = 64;                     // height of one lane in CSS pixels
  const LANE_GAP = 16;
  const COLORS = {
    sound: "#0d7a84", action: "#b8720b", joint: "#6a4fb3",
    key: "#8a94a2", keyLight: "#ccd3dc", match: "rgba(217, 58, 78, 0.14)",
    playhead: "#d93a4e", grid: "#e3e8ee", text: "#17202b", muted: "#5a6574",
  };

  let data = null;        // the "timeline" object of the last search response
  let matches = [];       // returned results (sound/action intervals)
  let truth = null;       // answer key of a sample clip, or null
  let now = 0;            // playhead time in seconds
  let onSeek = () => {};  // set by app.js

  // Lanes present in the data, in drawing order.
  function lanes() {
    if (!data) return [];
    const list = [];
    if (data.sound) list.push({ role: "sound", ...data.sound });
    if (data.action) list.push({ role: "action", ...data.action });
    if (data.joint && data.joint.scores && data.joint.scores.length)
      list.push({ role: "joint", display: "average (baseline)", events: [], ...data.joint });
    return list;
  }

  const plotWidth = () => canvas.clientWidth - PAD.left - PAD.right;
  const x = (t) => PAD.left + (Math.max(0, Math.min(t, data.duration)) / data.duration) * plotWidth();

  function resize() {
    if (!data) return;
    const n = lanes().length;
    const cssHeight = PAD.top + n * LANE_H + (n - 1) * LANE_GAP + PAD.bottom;
    const ratio = window.devicePixelRatio || 1;
    canvas.style.height = `${cssHeight}px`;
    canvas.width = Math.round(canvas.clientWidth * ratio);
    canvas.height = Math.round(cssHeight * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    draw();
  }

  // Answer-key intervals that belong to a lane (sample clips only).
  function keyFor(lane) {
    if (!truth) return { main: [], light: [] };
    if (lane.role === "sound") return { main: truth.sounds.filter((s) => s.label === lane.label), light: [] };
    if (lane.role === "action" && lane.label === "door_closing")
      return { main: truth.door_closing, light: truth.door_opening };
    if (lane.role === "action" && lane.label === "door_opening")
      return { main: truth.door_opening, light: truth.door_closing };
    return { main: [], light: [] };
  }

  // The shaded part of a returned result: where its sound and action overlap (calibrated search),
  // else its own start/end (free-text search, where sound or action can be null).
  function matchInterval(m) {
    if (m.sound && m.action) return [Math.max(m.sound.start, m.action.start), Math.min(m.sound.end, m.action.end)];
    if (typeof m.start === "number" && typeof m.end === "number") return [m.start, m.end];
    const e = m.sound || m.action;
    return e ? [e.start, e.end] : [0, 0];
  }

  function drawLane(lane, top) {
    const bottom = top + LANE_H;
    const scoreTop = top + 4, scoreBottom = bottom - 20;   // score area; bars below it
    const y = (v) => scoreBottom - Math.max(0, Math.min(1, v)) * (scoreBottom - scoreTop);
    const color = COLORS[lane.role];

    ctx.fillStyle = "#f4f6f9";
    ctx.fillRect(PAD.left, top, plotWidth(), LANE_H);
    ctx.fillStyle = COLORS.text;
    ctx.font = "600 13px \"Space Grotesk\", system-ui, sans-serif";
    ctx.textBaseline = "middle";
    const title = lane.role === "joint" ? "Baseline" : lane.kind === "picture" ? "Picture"
      : lane.role === "sound" ? "Sound" : "Action";
    ctx.fillText(title, 8, top + 14);
    ctx.font = "12px \"IBM Plex Sans\", system-ui, sans-serif";
    ctx.fillStyle = COLORS.muted;
    ctx.fillText(String(lane.display || "").slice(0, 18), 8, top + 32);

    // Returned matches, shaded across the lane.
    ctx.fillStyle = COLORS.match;
    for (const m of matches) {
      const [a, b] = matchInterval(m);
      if (b > a) ctx.fillRect(x(a), top, Math.max(2, x(b) - x(a)), LANE_H);
    }

    // Score line.
    if (lane.scores && lane.scores.length) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      lane.scores.forEach((v, i) => {
        const px = x(data.grid[i]), py = y(v);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }
    // Threshold.
    if (typeof lane.threshold === "number") {
      ctx.strokeStyle = color;
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(PAD.left, y(lane.threshold));
      ctx.lineTo(PAD.left + plotWidth(), y(lane.threshold));
      ctx.stroke();
      ctx.setLineDash([]);
    }
    // Detected events (coloured) and the answer key (grey), under the score area.
    ctx.fillStyle = color;
    for (const e of lane.events || []) ctx.fillRect(x(e.start), bottom - 17, Math.max(2, x(e.end) - x(e.start)), 7);
    const key = keyFor(lane);
    ctx.fillStyle = COLORS.keyLight;
    for (const k of key.light) ctx.fillRect(x(k.start), bottom - 8, Math.max(2, x(k.end) - x(k.start)), 5);
    ctx.fillStyle = COLORS.key;
    for (const k of key.main) ctx.fillRect(x(k.start), bottom - 8, Math.max(2, x(k.end) - x(k.start)), 5);
  }

  function drawAxis(top) {
    const d = data.duration;
    const step = d <= 12 ? 1 : d <= 40 ? 5 : d <= 120 ? 10 : d <= 300 ? 30 : 60;
    ctx.fillStyle = COLORS.muted;
    ctx.font = "11px \"IBM Plex Sans\", system-ui, sans-serif";
    ctx.textBaseline = "top";
    ctx.textAlign = "center";
    for (let t = 0; t <= d + 1e-9; t += step) {
      ctx.fillRect(x(t), top, 1, 4);
      ctx.fillText(`${t} s`, x(t), top + 6);
    }
    ctx.textAlign = "left";
  }

  function draw() {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    ctx.clearRect(0, 0, width, height);
    if (!data) return;
    const list = lanes();
    let top = PAD.top;
    for (const lane of list) {
      drawLane(lane, top);
      top += LANE_H + LANE_GAP;
    }
    drawAxis(top - LANE_GAP + 2);
    // Playhead.
    ctx.strokeStyle = COLORS.playhead;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x(now), PAD.top - 4);
    ctx.lineTo(x(now), top - LANE_GAP);
    ctx.stroke();
  }

  canvas.addEventListener("click", (event) => {
    if (!data) return;
    const rect = canvas.getBoundingClientRect();
    const t = ((event.clientX - rect.left - PAD.left) / plotWidth()) * data.duration;
    if (t >= 0 && t <= data.duration) onSeek(t);
  });
  window.addEventListener("resize", resize);

  return {
    show(timeline, results) {
      data = timeline || null;
      matches = results || [];
      box.hidden = !data;
      resize();
    },
    setTruth(answerKey) { truth = answerKey; draw(); },
    setTime(t) { now = t; if (data) draw(); },
    clear() { data = null; matches = []; truth = null; box.hidden = true; draw(); },
    set onSeek(fn) { onSeek = fn; },
  };
})();
