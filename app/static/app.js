"use strict";

// ---- application state ----------------------------------------------------
const state = {
  jobId: null,
  n: 0,
  width: 0,
  height: 0,
  calib: null,          // committed-on-server annotation draft kept locally
  boxes: [],            // one rect or null per image
  current: 0,
  mode: "occ",
  offsets: null,
  enabled: [],
  edges: [],
  hasComposite: false,
  missingPixels: 0,
  totalPixels: 0,
  message: "",
  imageUrls: [],
};

const $ = (sel) => document.querySelector(sel);
const canvas = $("#canvas");
const ctx = canvas.getContext("2d");
let drag = null; // {kind, start:{x,y}, rect}

// ---- small helpers --------------------------------------------------------
function toast(msg, ms = 3200) {
  const el = $("#toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { el.hidden = true; }, ms);
}

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  let data = null;
  try { data = await res.json(); } catch (_) { /* non-json */ }
  if (!res.ok) {
    const err = new Error((data && data.error) || `请求失败 (${res.status})`);
    err.payload = data;
    err.status = res.status;
    throw err;
  }
  return data;
}

function applyServerState(s) {
  state.n = s.n;
  state.width = s.width;
  state.height = s.height;
  state.calib = s.calib;
  state.boxes = s.boxes.map((b) => (b ? [...b] : null));
  state.offsets = s.offsets;
  state.enabled = s.enabled;
  state.edges = s.edges || [];
  state.hasComposite = !!s.has_composite;
  state.missingPixels = s.missing_pixels || 0;
  state.totalPixels = s.total_pixels || 0;
  state.message = s.message || "";
  if (state.current >= state.n) state.current = 0;
  // Images are immutable within a job; build their URLs once and keep the
  // canvas image cache valid across repeated state syncs.
  if (state.imageUrls.length !== state.n) {
    state.imageUrls = Array.from({ length: state.n }, (_, i) =>
      `/api/jobs/${state.jobId}/images/${i}`);
    cachedImages.length = 0;
  }
  // 服务端是试配状态的唯一权威（底图更新后会自动重解/清理试色点）。
  if (typeof syncTrialFromState === "function") syncTrialFromState(s);
}

function fmtOffset(v) {
  if (v === null || v === undefined) return "—";
  return (v >= 0 ? "+" : "") + v.toFixed(2);
}

// ---- canvas drawing -------------------------------------------------------
const cachedImages = [];

function redraw() {
  if (!state.n) return;
  const img = cachedImages[state.current];
  if (!img || !img.complete) { loadAndDraw(); return; }
  canvas.width = state.width;
  canvas.height = state.height;
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0);
  drawRects();
}

function loadAndDraw() {
  if (!state.n) return;
  const img = new Image();
  img.onload = () => {
    cachedImages[state.current] = img;
    redraw();
  };
  img.src = state.imageUrls[state.current];
}

function strokeRect(rect, color, label) {
  if (!rect) return;
  const [x0, y0, x1, y1] = rect;
  ctx.save();
  ctx.lineWidth = Math.max(1, Math.round(state.width / 256));
  ctx.strokeStyle = color;
  ctx.fillStyle = color + "33";
  ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
  ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, y1 - y0 - 1);
  ctx.font = `${Math.max(10, Math.round(state.width / 22))}px sans-serif`;
  const tw = ctx.measureText(label).width;
  ctx.fillStyle = color;
  ctx.fillRect(x0, Math.max(0, y0 - 14), tw + 8, 14);
  ctx.fillStyle = "#fff";
  ctx.fillText(label, x0 + 4, Math.max(11, y0 - 3));
  ctx.restore();
}

function drawRects() {
  if (state.calib) strokeRect(state.calib, "#1f6feb", "校准区");
  const b = state.boxes[state.current];
  if (b) strokeRect(b, "#d12f2f", `图${state.current + 1} 遮挡`);
  if (drag && drag.rect) {
    const color = drag.kind === "calib" ? "#1f6feb" : "#d12f2f";
    strokeRect(drag.rect, color, drag.kind === "calib" ? "校准区" : "遮挡框");
  }
}

function eventToImageCoord(ev) {
  const r = canvas.getBoundingClientRect();
  const x = Math.round((ev.clientX - r.left) * (canvas.width / r.width));
  const y = Math.round((ev.clientY - r.top) * (canvas.height / r.height));
  return {
    x: Math.max(0, Math.min(state.width - 1, x)),
    y: Math.max(0, Math.min(state.height - 1, y)),
  };
}

canvas.addEventListener("pointerdown", (ev) => {
  if (!state.n) return;
  canvas.setPointerCapture(ev.pointerId);
  const p = eventToImageCoord(ev);
  const kind = state.mode === "calib" ? "calib" : "occ";
  drag = { kind, start: p, rect: [p.x, p.y, p.x, p.y] };
});

canvas.addEventListener("pointermove", (ev) => {
  if (!drag) return;
  const p = eventToImageCoord(ev);
  drag.rect = [drag.start.x, drag.start.y, p.x, p.y];
  redraw();
});

canvas.addEventListener("pointerup", (ev) => {
  if (!drag) return;
  const p = eventToImageCoord(ev);
  const [sx, sy] = [drag.start.x, drag.start.y];
  const rect = [Math.min(sx, p.x), Math.min(sy, p.y), Math.max(sx, p.x), Math.max(sy, p.y)];
  const kind = drag.kind;
  drag = null;
  if (rect[2] - rect[0] < 2 || rect[3] - rect[1] < 2) {
    redraw();
    return; // treat tiny drags as no-op
  }
  if (kind === "calib") state.calib = rect;
  else state.boxes[state.current] = rect; // each image keeps at most one box
  redraw();
});

// ---- tabs & side panel ----------------------------------------------------
function renderTabs() {
  const tabs = $("#tabs");
  tabs.innerHTML = "";
  for (let i = 0; i < state.n; i++) {
    const t = document.createElement("button");
    t.type = "button";
    t.className = "tab" + (i === state.current ? " active" : "");
    const on = state.enabled[i];
    t.innerHTML = `图 ${i + 1}<span class="dot ${on ? "on" : "off"}"></span>`;
    t.title = on ? "已连通基准，参与合成" : "未连通基准，已停用";
    t.addEventListener("click", () => { state.current = i; renderAll(); });
    tabs.appendChild(t);
  }
}

function renderOffsetTable() {
  const tb = $("#offset-table tbody");
  tb.innerHTML = "";
  for (let i = 0; i < state.n; i++) {
    const tr = document.createElement("tr");
    const off = state.offsets ? state.offsets[i] : null;
    const on = state.enabled[i];
    tr.innerHTML =
      `<td>图 ${i + 1}${i === 0 ? "（基准）" : ""}</td>` +
      `<td>${fmtOffset(off)}</td>` +
      `<td><span class="tag ${on ? "ok" : "off"}">${on ? "可用" : "停用"}</span></td>`;
    tb.appendChild(tr);
  }
  const edgeEl = $("#edge-list");
  if (state.edges.length) {
    edgeEl.innerHTML = state.edges
      .map((e) => `<div>图${e.a + 1} ↔ 图${e.b + 1}：Δ=${e.d >= 0 ? "+" : ""}${e.d.toFixed(2)}（${e.npix} 个校准像素）</div>`)
      .join("");
  } else {
    edgeEl.innerHTML = "<div>暂无满足 ≥16 个共用像素的约束</div>";
  }
}

function renderStatus() {
  const el = $("#status-msg");
  el.textContent = state.message || "请先圈定共用校准区，并为每张照片画遮挡框";
  el.className = "status";
  if (/冲突|失败|错误/.test(state.message)) el.classList.add("err");
  else if (/完成|已/.test(state.message)) el.classList.add("ok");
}

function renderComposite() {
  const img = $("#composite-img");
  const meta = $("#composite-meta");
  const dl = $("#download-png");
  if (!state.hasComposite) {
    img.hidden = true;
    img.removeAttribute("src");
    dl.disabled = true;
    meta.textContent = "尚未合成";
    return;
  }
  dl.disabled = false;
  const pct = state.totalPixels ? (100 * state.missingPixels / state.totalPixels).toFixed(2) : "0";
  meta.textContent = `待补拍像素 ${state.missingPixels} / ${state.totalPixels}（${pct}%），少于两张可用值的位置已标记`;
  const overlay = $("#toggle-overlay").checked;
  const url = `/api/jobs/${state.jobId}/${overlay ? "composite-overlay.png" : "composite.png"}?t=${Date.now()}`;
  img.src = url;
  img.hidden = false;
}

function renderAll() {
  renderTabs();
  renderOffsetTable();
  renderStatus();
  renderComposite();
  redraw();
  if (typeof renderTrial === "function") renderTrial();
}

// ---- upload / sample ------------------------------------------------------
async function createJobAndUpload(files) {
  if (files.length < 3 || files.length > 8) {
    toast("需要 3–8 张图片"); return;
  }
  const badName = Array.from(files).find((f) => !/\.png$/i.test(f.name));
  if (badName) { toast(`仅支持 PNG：${badName.name}`); return; }
  try {
    const job = await api("/api/jobs", { method: "POST" });
    state.jobId = job.job_id;
    const fd = new FormData();
    files.forEach((f) => fd.append("images", f));
    const s = await api(`/api/jobs/${state.jobId}/images`, { method: "POST", body: fd });
    applyServerState(s);
    $("#workspace").hidden = false;
    renderAll();
    toast("上传成功，请圈定校准区");
  } catch (e) { toast(e.message); }
}

$("#file-input").addEventListener("change", (ev) => {
  const files = ev.target.files;
  if (files && files.length) createJobAndUpload(Array.from(files));
  ev.target.value = "";
});

$("#load-samples").addEventListener("click", async () => {
  try {
    const job = await api("/api/jobs", { method: "POST" });
    state.jobId = job.job_id;
    const s = await api(`/api/jobs/${state.jobId}/samples`, { method: "POST" });
    applyServerState(s);
    $("#workspace").hidden = false;
    renderAll();
    toast("已载入 5 张示例照片及预置标注");
  } catch (e) { toast(e.message); }
});

// ---- toolbar actions ------------------------------------------------------
document.querySelectorAll('input[name="mode"]').forEach((r) => {
  r.addEventListener("change", () => {
    state.mode = document.querySelector('input[name="mode"]:checked').value;
    $("#mode-hint").textContent = state.mode === "calib"
      ? "模式：拖动圈定所有照片共用的校准区（替换原校准区）"
      : "模式：在当前照片上拖动画遮挡框（每张图至多一个）";
  });
});

$("#clear-box").addEventListener("click", () => {
  if (!state.n) return;
  state.boxes[state.current] = null;
  redraw();
  toast(`已清除图 ${state.current + 1} 的遮挡框（应用后生效）`);
});

$("#clear-calib").addEventListener("click", () => {
  state.calib = null;
  redraw();
  toast("已清除校准区（应用后生效）");
});

$("#apply").addEventListener("click", async () => {
  if (!state.jobId) return;
  try {
    const s = await api(`/api/jobs/${state.jobId}/annotation`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ calib: state.calib, boxes: state.boxes }),
    });
    applyServerState(s.state);
    renderAll();
    toast("标注已应用");
  } catch (e) {
    if (e.status === 409 && e.payload && e.payload.state) {
      // Contradiction: server kept the previous good annotation/base map.
      applyServerState(e.payload.state);
      renderAll();
      toast("约束冲突：已保留上次标注与底图，请调整后重试", 6000);
    } else {
      toast(e.message);
    }
  }
});

$("#toggle-overlay").addEventListener("change", renderComposite);

$("#download-png").addEventListener("click", () => {
  if (!state.jobId) return;
  const a = document.createElement("a");
  a.href = `/api/jobs/${state.jobId}/composite.png?download=1&t=${Date.now()}`;
  a.download = "base_map.png";
  a.click();
});

// ---- 灰度试配小样 ---------------------------------------------------------
// 试配草稿保存在浏览器端，点击“求解小样”才提交；底图更新后服务端会自动
// 用新底图重解小样，并删掉落在已恢复实拍值位置上的试色点。
const trial = {
  mode: "region",
  region: null,       // [x0, y0, x1, y1]，半开
  line: null,         // {orientation: "h"|"v", at}
  points: [],         // {x, y, value}
  result: null,
  dragging: null,
};

const compImg = $("#composite-img");
const overlay = $("#composite-overlay");
const octx = overlay.getContext("2d");
const trialCanvas = $("#trial-canvas");
const tctx = trialCanvas.getContext("2d");

function trialEnabled() {
  return state.hasComposite;
}

function syncTrialFromState(s) {
  trial.region = s.trial_region ? [...s.trial_region] : null;
  trial.line = s.trial_line ? { ...s.trial_line } : null;
  trial.points = (s.trial_points || []).map((p) => ({ ...p }));
  trial.result = s.trial_result || null;
}

function compositeCoord(ev) {
  const r = overlay.getBoundingClientRect();
  const x = Math.round((ev.clientX - r.left) * (overlay.width / r.width));
  const y = Math.round((ev.clientY - r.top) * (overlay.height / r.height));
  return {
    x: Math.max(0, Math.min(state.width - 1, x)),
    y: Math.max(0, Math.min(state.height - 1, y)),
  };
}

function drawCompositeOverlay() {
  if (!trialEnabled()) { overlay.hidden = true; return; }
  overlay.width = state.width;
  overlay.height = state.height;
  overlay.hidden = false;
  octx.clearRect(0, 0, overlay.width, overlay.height);
  if (trial.region) {
    const [x0, y0, x1, y1] = trial.region;
    octx.save();
    octx.lineWidth = Math.max(1, Math.round(state.width / 200));
    octx.strokeStyle = "#00c9c9";
    octx.fillStyle = "rgba(0, 201, 201, 0.12)";
    octx.fillRect(x0, y0, x1 - x0, y1 - y0);
    octx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, y1 - y0 - 1);
    octx.restore();
  }
  if (trial.line && trial.region) {
    const [x0, y0, x1, y1] = trial.region;
    octx.save();
    octx.strokeStyle = "#00c9c9";
    octx.lineWidth = Math.max(1, Math.round(state.width / 160));
    octx.beginPath();
    if (trial.line.orientation === "h") {
      octx.moveTo(x0, trial.line.at); octx.lineTo(x1, trial.line.at);
    } else {
      octx.moveTo(trial.line.at, y0); octx.lineTo(trial.line.at, y1);
    }
    octx.stroke();
    octx.restore();
  }
  if (trial.dragging && trial.dragging.rect) {
    const [x0, y0, x1, y1] = trial.dragging.rect;
    octx.save();
    octx.lineWidth = 1;
    octx.strokeStyle = "#ff8c00";
    octx.strokeRect(x0 + 0.5, y0 + 0.5, Math.max(1, x1 - x0), Math.max(1, y1 - y0));
    octx.restore();
  }
  for (const p of trial.points) {
    octx.save();
    octx.fillStyle = "#ff8c00";
    octx.strokeStyle = "#fff";
    octx.lineWidth = 1;
    octx.beginPath();
    octx.arc(p.x + 0.5, p.y + 0.5, Math.max(2, state.width / 90), 0, Math.PI * 2);
    octx.fill();
    octx.stroke();
    octx.restore();
  }
}

function renderTrialSample() {
  const status = $("#trial-status");
  const dl = $("#trial-download");
  if (!trial.result) {
    tctx.clearRect(0, 0, trialCanvas.width, trialCanvas.height);
    trialCanvas.width = 10; trialCanvas.height = 10;
    dl.disabled = true;
    status.textContent = trialEnabled()
      ? "在底图上圈定选区后点击“求解小样”"
      : "请先应用标注并合成底图";
    return;
  }
  dl.disabled = false;
  const r = trial.result;
  const grid = r.grid;
  const bh = grid.length, bw = grid[0].length;
  const cell = Math.max(10, Math.min(22, Math.floor(300 / bw)));
  trialCanvas.width = bw * cell;
  trialCanvas.height = bh * cell;
  const kindStyle = {
    real: { border: "#d2d2d2" },
    trial: { border: "#ff8c00" },
    estimate: { border: "#1f6feb" },
    missing: { fill: "#301e22", border: "#dc3c3c" },
  };
  for (let ly = 0; ly < bh; ly++) {
    for (let lx = 0; lx < bw; lx++) {
      const c = grid[ly][lx];
      const st = kindStyle[c.kind];
      const fill = st.fill || `rgb(${c.value},${c.value},${c.value})`;
      tctx.fillStyle = fill;
      tctx.fillRect(lx * cell, ly * cell, cell, cell);
      tctx.strokeStyle = st.border;
      tctx.lineWidth = 1;
      tctx.strokeRect(lx * cell + 0.5, ly * cell + 0.5, cell - 1, cell - 1);
    }
  }
  if (r.line) {
    const [x0, y0] = r.region;
    tctx.save();
    tctx.strokeStyle = "#00c9c9";
    tctx.lineWidth = 2;
    tctx.beginPath();
    if (r.line.orientation === "h") {
      const y = (r.line.at - y0) * cell;
      tctx.moveTo(0, y); tctx.lineTo(bw * cell, y);
    } else {
      const x = (r.line.at - x0) * cell;
      tctx.moveTo(x, 0); tctx.lineTo(x, bh * cell);
    }
    tctx.stroke();
    tctx.restore();
  }
  const c = r.counts;
  status.textContent =
    `实拍 ${c.real} · 试填 ${c.trial} · 估算 ${c.estimate} · 仍待补拍 ${c.missing}` +
    `｜取整前最大均值残差 ${r.max_residual}（≤0.01），迭代 ${r.iterations} 轮` +
    (r.dropped_points ? `｜底图更新已自动移除 ${r.dropped_points} 个恢复实拍的试色点` : "");
}

function renderTrial() {
  $("#trial-solve").disabled = !trialEnabled() || !trial.region;
  drawCompositeOverlay();
  renderTrialSample();
}

document.querySelectorAll('input[name="trial-mode"]').forEach((radio) => {
  radio.addEventListener("change", () => {
    trial.mode = document.querySelector('input[name="trial-mode"]:checked').value;
  });
});

overlay.addEventListener("pointerdown", (ev) => {
  if (!trialEnabled()) return;
  overlay.setPointerCapture(ev.pointerId);
  const p = compositeCoord(ev);
  if (trial.mode === "region") {
    trial.dragging = { kind: "region", start: p, rect: [p.x, p.y, p.x, p.y] };
  }
});

overlay.addEventListener("pointermove", (ev) => {
  if (!trial.dragging) return;
  const p = compositeCoord(ev);
  const s = trial.dragging.start;
  trial.dragging.rect = [s.x, s.y, p.x, p.y];
  drawCompositeOverlay();
});

overlay.addEventListener("pointerup", (ev) => {
  if (!trial.dragging) return;
  const p = compositeCoord(ev);
  const s = trial.dragging.start;
  trial.dragging = null;
  const rect = [Math.min(s.x, p.x), Math.min(s.y, p.y),
                Math.max(s.x, p.x) + 1, Math.max(s.y, p.y) + 1];
  if (rect[2] - rect[0] < 1 || rect[3] - rect[1] < 1) {
    drawCompositeOverlay();
    return;
  }
  const w = rect[2] - rect[0], h = rect[3] - rect[1];
  if (w > 32 || h > 32) {
    toast(`试配选区宽、高均不能超过 32 像素（当前 ${w}×${h}）`);
    drawCompositeOverlay();
    return;
  }
  // 重画选区：分色线与试色点不再保证有效，一并清空。
  trial.region = rect;
  trial.line = null;
  trial.points = [];
  renderTrial();
});

overlay.addEventListener("click", (ev) => {
  if (!trialEnabled() || !trial.region) return;
  const p = compositeCoord(ev);
  const [x0, y0, x1, y1] = trial.region;
  const inside = x0 <= p.x && p.x < x1 && y0 <= p.y && p.y < y1;
  if (trial.mode === "line") {
    if (!inside) { toast("分色线必须画在选区内的格边上"); return; }
    const orientation = $("#trial-line-orient").value;
    if (orientation === "h") {
      const at = Math.min(y1, Math.max(y0 + 1, p.y));
      if (!(y0 < at && at < y1)) { toast("横向分色线必须贯穿选区内部"); return; }
      trial.line = { orientation: "h", at };
    } else {
      const at = Math.min(x1, Math.max(x0 + 1, p.x));
      if (!(x0 < at && at < x1)) { toast("纵向分色线必须贯穿选区内部"); return; }
      trial.line = { orientation: "v", at };
    }
    drawCompositeOverlay();
    return;
  }
  if (trial.mode === "point") {
    if (!inside) { toast("试色点必须落在选区内"); return; }
    const existing = trial.points.findIndex((q) => q.x === p.x && q.y === p.y);
    if (existing >= 0) {
      trial.points.splice(existing, 1);  // 再点一次取消
      drawCompositeOverlay();
      return;
    }
    if (trial.points.length >= 4) {
      toast("试色点最多 4 个");
      return;
    }
    const value = Number($("#trial-gray").value);
    if (!Number.isInteger(value) || value < 0 || value > 255) {
      toast("试色灰度必须是 0–255 的整数");
      return;
    }
    trial.points.push({ x: p.x, y: p.y, value });
    drawCompositeOverlay();
  }
});

$("#trial-clear-line").addEventListener("click", () => {
  trial.line = null;
  drawCompositeOverlay();
});

$("#trial-clear-points").addEventListener("click", () => {
  trial.points = [];
  drawCompositeOverlay();
});

$("#trial-clear-all").addEventListener("click", async () => {
  if (!state.jobId) return;
  try {
    const s = await api(`/api/jobs/${state.jobId}/trial`, { method: "DELETE" });
    applyServerState(s.state);
    syncTrialFromState(s.state);
    renderAll();
    toast("已清空试配");
  } catch (e) { toast(e.message); }
});

$("#trial-solve").addEventListener("click", async () => {
  if (!state.jobId || !trial.region) return;
  try {
    const s = await api(`/api/jobs/${state.jobId}/trial`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        region: trial.region,
        line: trial.line,
        points: trial.points,
      }),
    });
    applyServerState(s.state);
    syncTrialFromState(s.state);
    renderAll();
    const r = s.state.trial_result;
    toast(`小样已求解：估算 ${r.counts.estimate} 点，仍待补拍 ${r.counts.missing} 点`);
  } catch (e) { toast(e.message); }
});

$("#trial-download").addEventListener("click", () => {
  if (!state.jobId || !trial.result) return;
  const a = document.createElement("a");
  a.href = `/api/jobs/${state.jobId}/trial-sample.png?t=${Date.now()}`;
  a.download = "trial_sample.png";
  a.click();
});
