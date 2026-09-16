const $ = (id) => document.getElementById(id);
const state = { dataset: null, scenario: null, frameIndex: 0, playing: false, timer: null };
const fmt = (value, digits = 2) => Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "—";
const PROFILE_LABELS = { legacy8: "Legacy 8 body rays / 旧8方向body ray", front_tof: "Front 8×8 ToF preview / 前方8×8 ToFプレビュー", surround6: "Surround 6 narrow rays / 周囲6本狭角ray" };
const SCENARIO_LABELS = { frontal_approach: "Frontal approach / 正面接近", lateral_crossing: "Lateral crossing / 横断", blindside_crossing: "Blind-side crossing / 死角側横断", overhead_descent: "Overhead descent / 上方下降", occluded_behind_wall: "Occluded behind wall / 壁の裏で遮蔽" };

function showError(message) { $("error").textContent = `Sensor lab unavailable / センサ実験室利用不可: ${message}`; }

function currentFrame() { return state.scenario?.frames?.[state.frameIndex] || null; }

function metricText(profile, metric) {
  const detection = metric?.detection_fraction;
  const first = metric?.first_detection_s;
  return `${(Number(detection) * 100).toFixed(1)}% target-hit coverage / target-hitカバレッジ · first ${first == null ? "—" : `${fmt(first, 2)} s`}`;
}

function renderProfile(profile, measurement, metric) {
  const card = document.createElement("article"); card.className = "panel profile-card";
  const heading = document.createElement("div"); heading.className = "panel-title";
  heading.innerHTML = `<h2>${PROFILE_LABELS[profile.id] || profile.label} <small>${profile.id}</small></h2><span>${metricText(profile, metric)}</span>`;
  card.appendChild(heading);
  const metadata = document.createElement("p"); metadata.className = "profile-meta mono";
  metadata.textContent = `${profile.rows}×${profile.cols} · range ${fmt(profile.range_m, 1)} m · ${fmt(profile.hz, 0)} Hz · latency ${fmt(profile.latency_s, 2)} s`;
  card.appendChild(metadata);
  const grid = document.createElement("div"); grid.className = "sensor-grid"; grid.style.setProperty("--cols", profile.cols);
  const ranges = measurement?.ranges || [];
  const hits = measurement?.target_hits || [];
  const rangeValidity = measurement?.range_valid || [];
  const valid = Boolean(measurement?.valid);
  for (let index = 0; index < profile.rows * profile.cols; index += 1) {
    const range = ranges[index]; const cell = document.createElement("div");
    const rangeKnown = valid && range != null && (rangeValidity.length === 0 || rangeValidity[index] !== false);
    const sampleMissing = !valid;
    const isUnknown = !sampleMissing && !rangeKnown;
    const isClear = rangeKnown && Number(range) >= Number(measurement.max_range_m ?? profile.range_m) - 0.05 && !hits[index];
    cell.className = `sensor-cell ${sampleMissing ? "missing" : isUnknown ? "unknown" : isClear ? "clear" : hits[index] ? "hit" : "return"}`;
    cell.title = sampleMissing ? "missing or unknown sample / 欠測または不明" : isUnknown ? "unknown range / 距離不明" : hits[index] ? "evaluation ground-truth target hit / 評価用target hit" : isClear ? "no return within ideal range / 理想ray範囲内で交差なし" : `${fmt(range, 2)} m`;
    cell.textContent = sampleMissing ? "—" : isUnknown ? "?" : fmt(range, 2);
    grid.appendChild(cell);
  }
  card.appendChild(grid);
  const details = document.createElement("div"); details.className = "measurement-details";
  const age = measurement?.age_s == null ? "—" : `${fmt(measurement.age_s, 2)} s`;
  const sampleState = measurement?.valid ? "valid / 有効" : measurement?.age_s != null ? "invalid or unknown / 無効・不明" : "missing or unavailable / 欠測・利用不可";
  details.innerHTML = `<span>${sampleState}</span><span>age / 年齢 ${age}</span><span>detected (GT) / 検出(正解) ${measurement?.detected ? "YES / はい" : "no / いいえ"}</span>`;
  card.appendChild(details);
  return card;
}

function drawTopdown() {
  const canvas = $("topdown"); const context = canvas.getContext("2d");
  const width = canvas.width; const height = canvas.height;
  context.fillStyle = "#08101a"; context.fillRect(0, 0, width, height);
  const frames = state.scenario?.frames || []; const frame = currentFrame();
  const all = frames.map((item) => item.object_position).filter((position) => Array.isArray(position));
  const bound = Math.max(5, ...all.flatMap((position) => [Math.abs(position[0]), Math.abs(position[1])])) + 1;
  const map = (position) => [width / 2 + position[0] / bound * (width * 0.43), height / 2 - position[1] / bound * (height * 0.43)];
  context.strokeStyle = "#1d2d42"; context.lineWidth = 1;
  for (let value = -bound; value <= bound; value += 1) {
    const x = map([value, 0])[0]; const y = map([0, value])[1];
    context.beginPath(); context.moveTo(x, 0); context.lineTo(x, height); context.stroke(); context.beginPath(); context.moveTo(0, y); context.lineTo(width, y); context.stroke();
    if (x >= 0 && x <= width) { context.fillStyle = "#65748a"; context.font = "9px ui-monospace"; context.fillText(`${value}m`, x + 2, height - 21); }
    if (y >= 0 && y <= height) { context.fillStyle = "#65748a"; context.font = "9px ui-monospace"; context.fillText(`${value}m`, 3, y - 2); }
  }
  const origin = map([0, 0]);
  const scale = (width * 0.43) / bound;
  const drawSector = (angle, halfAngle, radius, color, label) => {
    context.save(); context.strokeStyle = color; context.fillStyle = color; context.lineWidth = 1.5;
    context.beginPath(); context.moveTo(origin[0], origin[1]); context.arc(origin[0], origin[1], radius * scale, angle - halfAngle, angle + halfAngle); context.closePath(); context.globalAlpha = 0.12; context.fill(); context.globalAlpha = 0.7; context.stroke(); context.restore();
    context.fillStyle = color; context.font = "10px ui-monospace"; context.fillText(label, origin[0] + Math.cos(angle) * radius * scale * 0.72 - 18, origin[1] + Math.sin(angle) * radius * scale * 0.72);
  };
  drawSector(0, Math.PI / 4, 4, "#69d6e8", "FOV 90°");
  drawSector(0, Math.PI / 8, 4, "#f6c969", "ToF 45°");
  context.fillStyle = "#69d6e8"; context.beginPath(); context.arc(origin[0], origin[1], 5, 0, Math.PI * 2); context.fill();
  context.strokeStyle = "#69d6e8"; context.lineWidth = 2; context.beginPath(); context.moveTo(origin[0], origin[1]); context.lineTo(origin[0] + scale * 1.1, origin[1]); context.stroke(); context.beginPath(); context.moveTo(origin[0] + scale * 1.1, origin[1]); context.lineTo(origin[0] + scale * 0.85, origin[1] - 5); context.lineTo(origin[0] + scale * 0.85, origin[1] + 5); context.closePath(); context.fill();
  context.fillStyle = "#69d6e8"; context.font = "10px ui-monospace"; context.fillText("body origin [0,0,1.2]", origin[0] + 8, origin[1] + 16); context.fillText("+X forward / 前方", origin[0] + scale * 0.7, origin[1] - 8); context.fillText("+Y left / 左", origin[0] - 27, origin[1] - scale * 0.8);
  if (state.scenario?.id === "occluded_behind_wall") { const wallA = map([1.85, -1.1]); const wallB = map([2.15, 1.1]); context.fillStyle = "rgba(211,145,93,.35)"; context.fillRect(wallA[0], wallB[1], wallB[0] - wallA[0], wallA[1] - wallB[1]); context.strokeStyle = "#d3915d"; context.strokeRect(wallA[0], wallB[1], wallB[0] - wallA[0], wallA[1] - wallB[1]); context.fillStyle = "#d3915d"; context.fillText("occluder x=2, half .15×1.1m / 遮蔽壁", wallA[0] + 5, wallB[1] + 15); }
  context.strokeStyle = "#69d6e8"; context.lineWidth = 2; context.beginPath();
  frames.forEach((item, index) => { const point = map(item.object_position || [0, 0]); if (index === 0) context.moveTo(...point); else context.lineTo(...point); }); context.stroke();
  if (frame?.object_position) { const point = map(frame.object_position); context.strokeStyle = "#ff7e82"; context.lineWidth = 1; context.beginPath(); context.arc(point[0], point[1], Math.max(3, 0.25 * scale), 0, Math.PI * 2); context.stroke(); context.fillStyle = "#ff7e82"; context.beginPath(); context.arc(point[0], point[1], 7, 0, Math.PI * 2); context.fill(); context.fillStyle = "#edf3ff"; context.font = "12px ui-monospace"; context.fillText(`target z=${fmt(frame.object_position[2], 2)} m · radius .25m`, point[0] + 10, point[1] - 10); }
  context.fillStyle = "#8e9bb1"; context.font = "11px ui-monospace"; context.fillText("+Y left / 左 ↑", 12, 20); context.fillText("+X forward / 前方 →", width - 135, height - 12); context.fillText("MuJoCo fixed-body geometry only / 固定body形状のみ", 12, height - 12);
}

function render() {
  const frame = currentFrame(); if (!frame || !state.dataset) return;
  $("frame-slider").max = Math.max(0, state.scenario.frames.length - 1); $("frame-slider").value = state.frameIndex;
  $("frame-label").textContent = `${state.frameIndex + 1}/${state.scenario.frames.length}`;
  $("frame-info").textContent = `t ${fmt(frame.t, 2)} s`;
  $("frame-values").innerHTML = `<div><dt>time / 時刻</dt><dd>${fmt(frame.t, 2)} s</dd></div><div><dt>target x/y/z / target座標</dt><dd>${frame.object_position.map((value) => fmt(value, 2)).join(", ")} m</dd></div>`;
  $("profile-grid").replaceChildren(...state.dataset.profiles.map((profile) => renderProfile(profile, frame.measurements?.[profile.id], state.scenario.metrics?.[profile.id])));
  drawTopdown();
}

function setScenario(index) { state.scenario = state.dataset.scenarios[index]; state.frameIndex = 0; render(); }

function togglePlay() {
  state.playing = !state.playing; $("play-button").textContent = state.playing ? "Pause / 一時停止" : "Play / 再生";
  if (state.timer) { clearInterval(state.timer); state.timer = null; }
  const advance = () => {
    if (!state.playing || !state.scenario || state.frameIndex >= state.scenario.frames.length - 1) {
      state.playing = false; state.timer = null; $("play-button").textContent = "Play / 再生"; return;
    }
    const current = state.scenario.frames[state.frameIndex]; const next = state.scenario.frames[state.frameIndex + 1];
    const delay = Math.max(16, Math.min(1000, (Number(next.t) - Number(current.t)) * 1000));
    state.timer = setTimeout(() => { state.frameIndex += 1; render(); advance(); }, Number.isFinite(delay) ? delay : 50);
  };
  if (state.playing) advance();
}

async function start() {
  try {
    const response = await fetch("/sensor-lab/scenarios.json", { cache: "no-store" }); if (!response.ok) throw new Error(`HTTP ${response.status}`);
    state.dataset = await response.json();
    $("assumptions").innerHTML = `<h3>Assumptions / 前提</h3>${(state.dataset.assumptions || []).map((text) => `<p>${text}</p>`).join("")}`;
    const select = $("scenario-select"); select.replaceChildren(...(state.dataset.scenarios || []).map((scenario, index) => { const option = document.createElement("option"); option.value = index; option.textContent = SCENARIO_LABELS[scenario.id] || `${scenario.label} / ${scenario.id}`; return option; }));
    select.addEventListener("change", (event) => setScenario(Number(event.target.value)));
    $("frame-slider").disabled = false; $("frame-slider").addEventListener("input", (event) => { state.frameIndex = Number(event.target.value); render(); });
    $("play-button").addEventListener("click", togglePlay);
    setScenario(0);
  } catch (error) { showError(error.message); }
}

start();
