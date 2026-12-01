import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";

// ---------------------------------------------------------------------------
// Global Hub State
// ---------------------------------------------------------------------------
const state = {
  view: "sim",
  camMode: "orbit",
  waypointMode: false,
  audioEnabled: true,
  paused: false,
  lastQuackSeq: 0,
  catalog: [],
  policyFilter: "all",
  runs: [],
  selectedRun: null,
  runMetrics: [],
  skills: [],
  emotions: [],
  companion: null,
  lastFrame: null,
  scopeHistory: [], // { tilt, torque, vx }
  recorder: null,
  recordedChunks: [],
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function showToast(msg) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove("show"), 2600);
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

// ---------------------------------------------------------------------------
// Synthesized Web Audio Duck Quack
// ---------------------------------------------------------------------------
let audioCtx = null;
function playQuack(style = "happy") {
  if (!state.audioEnabled) return;
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") audioCtx.resume();
    const now = audioCtx.currentTime;
    const patterns = {
      happy: [
        { f0: 540, f1: 780, d: 0.11, t: 0.0 },
        { f0: 620, f1: 920, d: 0.13, t: 0.14 },
      ],
      playful: [
        { f0: 660, f1: 980, d: 0.09, t: 0.0 },
        { f0: 760, f1: 1080, d: 0.09, t: 0.11 },
        { f0: 580, f1: 880, d: 0.12, t: 0.22 },
      ],
      curious: [{ f0: 440, f1: 720, d: 0.17, t: 0.0 }],
      proud: [
        { f0: 500, f1: 680, d: 0.12, t: 0.0 },
        { f0: 680, f1: 960, d: 0.18, t: 0.15 },
      ],
      alarm: [
        { f0: 880, f1: 520, d: 0.10, t: 0.0 },
        { f0: 920, f1: 540, d: 0.10, t: 0.12 },
      ],
      sleepy: [{ f0: 390, f1: 270, d: 0.26, t: 0.0 }],
    };
    const notes = patterns[style] || patterns.happy;
    for (const n of notes) {
      const osc = audioCtx.createOscillator();
      const filter = audioCtx.createBiquadFilter();
      const gain = audioCtx.createGain();
      osc.type = "sawtooth";
      osc.frequency.setValueAtTime(n.f0, now + n.t);
      osc.frequency.exponentialRampToValueAtTime(n.f1, now + n.t + n.d);
      filter.type = "bandpass";
      filter.frequency.setValueAtTime(1150, now + n.t);
      filter.Q.setValueAtTime(3.8, now + n.t);
      gain.gain.setValueAtTime(0.001, now + n.t);
      gain.gain.linearRampToValueAtTime(0.09, now + n.t + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, now + n.t + n.d);
      osc.connect(filter);
      filter.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(now + n.t);
      osc.stop(now + n.t + n.d + 0.02);
    }
  } catch (_) {}
}

// ---------------------------------------------------------------------------
// Three.js 3D MicroDuck STL Scene + Click-to-Follow Waypoint
// ---------------------------------------------------------------------------
const viewportCanvas = $("#viewport-canvas");
const renderer = new THREE.WebGLRenderer({ canvas: viewportCanvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.08;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0f1216);
scene.fog = new THREE.Fog(0x0f1216, 4.5, 11.0);

const camera = new THREE.PerspectiveCamera(42, 16 / 9, 0.01, 40);
camera.position.set(0.52, 0.36, 0.44);

const controls = new OrbitControls(camera, viewportCanvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, 0.13, 0);

// Studio lighting
const hemi = new THREE.HemisphereLight(0xf6f8fc, 0x262b33, 1.15);
scene.add(hemi);

const keyLight = new THREE.DirectionalLight(0xfff5e4, 1.55);
keyLight.position.set(1.8, 3.2, 1.6);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(1024, 1024);
keyLight.shadow.camera.near = 0.2;
keyLight.shadow.camera.far = 8;
const d = 1.6;
keyLight.shadow.camera.left = -d;
keyLight.shadow.camera.right = d;
keyLight.shadow.camera.top = d;
keyLight.shadow.camera.bottom = -d;
scene.add(keyLight);

const rimLight = new THREE.DirectionalLight(0x9ec5ff, 0.55);
rimLight.position.set(-2.0, 1.4, -1.6);
scene.add(rimLight);

// Matte workshop floor (subtle distance circles, zero busy grid wallpaper)
const floorGeo = new THREE.PlaneGeometry(16, 16);
const floorMat = new THREE.MeshStandardMaterial({ color: 0x161a20, roughness: 0.9, metalness: 0.05 });
const floorMesh = new THREE.Mesh(floorGeo, floorMat);
floorMesh.rotation.x = -Math.PI / 2;
floorMesh.receiveShadow = true;
scene.add(floorMesh);

// Subtle polar distance rings at 0.5 m and 1.0 m
for (const radius of [0.5, 1.0, 2.0]) {
  const ring = new THREE.Mesh(
    new THREE.RingGeometry(radius - 0.004, radius + 0.004, 64),
    new THREE.MeshBasicMaterial({ color: 0x2a313b, side: THREE.DoubleSide })
  );
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = 0.001;
  scene.add(ring);
}

// Companion Waypoint Beacon
const waypointGroup = new THREE.Group();
const wpRing = new THREE.Mesh(
  new THREE.RingGeometry(0.055, 0.075, 32),
  new THREE.MeshBasicMaterial({ color: 0xe89b2d, side: THREE.DoubleSide })
);
wpRing.rotation.x = -Math.PI / 2;
wpRing.position.y = 0.003;
const wpDot = new THREE.Mesh(
  new THREE.SphereGeometry(0.016, 16, 16),
  new THREE.MeshStandardMaterial({ color: 0xf3ad47, emissive: 0xe89b2d, emissiveIntensity: 0.6 })
);
wpDot.position.y = 0.03;
waypointGroup.add(wpRing, wpDot);
waypointGroup.visible = false;
scene.add(waypointGroup);

// MuJoCo Z-up -> Three.js Y-up coordinate conversion
const bodyGroups = new Map();
function mjPosToThree(p) {
  return new THREE.Vector3(p[0], p[2], -p[1]);
}
const Z_TO_Y = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2);
function mjQuatToThree(q) {
  // MuJoCo wxyz -> Three xyzw
  const qMj = new THREE.Quaternion(q[1], q[2], q[3], q[0]);
  return Z_TO_Y.clone().multiply(qMj);
}

async function initRobotMeshes() {
  const entries = await apiJson("/api/scene/meshes");
  const loader = new STLLoader();
  const meshCache = new Map();

  for (const e of entries) {
    if (!bodyGroups.has(e.body)) {
      const grp = new THREE.Group();
      scene.add(grp);
      bodyGroups.set(e.body, grp);
    }
    const grp = bodyGroups.get(e.body);
    let geomPromise = meshCache.get(e.mesh);
    if (!geomPromise) {
      geomPromise = new Promise((resolve) => {
        loader.load(
          `/api/assets/${encodeURIComponent(e.mesh)}`,
          (g) => {
            g.computeVertexNormals();
            resolve(g);
          },
          undefined,
          () => resolve(null)
        );
      });
      meshCache.set(e.mesh, geomPromise);
    }
    const geom = await geomPromise;
    if (!geom) continue;
    const rgba = e.rgba || [0.85, 0.85, 0.85, 1.0];
    const color = new THREE.Color(rgba[0], rgba[1], rgba[2]);
    const mat = new THREE.MeshStandardMaterial({
      color,
      roughness: 0.42,
      metalness: 0.12,
    });
    const m = new THREE.Mesh(geom, mat);
    m.castShadow = true;
    m.receiveShadow = true;
    m.position.set(e.pos[0], e.pos[1], e.pos[2]);
    m.quaternion.set(e.quat[1], e.quat[2], e.quat[3], e.quat[0]);
    grp.add(m);
  }
}

function resizeViewport() {
  const wrap = $("#viewport-wrap");
  if (!wrap) return;
  const w = wrap.clientWidth || 640;
  const h = wrap.clientHeight || 400;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resizeViewport);

// Click-to-follow raycast on floor
const raycaster = new THREE.Raycaster();
const mouseNdc = new THREE.Vector2();
viewportCanvas.addEventListener("click", async (ev) => {
  if (!state.waypointMode) return;
  const rect = viewportCanvas.getBoundingClientRect();
  mouseNdc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  mouseNdc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(mouseNdc, camera);
  const hits = raycaster.intersectObject(floorMesh);
  if (hits.length > 0) {
    const pt = hits[0].point;
    // Three (x, y, z) -> MuJoCo (x, -z)
    const mjX = Number(pt.x.toFixed(2));
    const mjY = Number((-pt.z).toFixed(2));
    try {
      const comp = await apiJson("/api/companion/target", {
        method: "POST",
        body: JSON.stringify({ x: mjX, y: mjY }),
      });
      renderCompanionState(comp);
      showToast(`Companion waypoint set to (${mjX}, ${mjY})`);
    } catch (e) {
      showToast(`Waypoint error: ${e.message}`);
    }
  }
});

let duckCenterThree = new THREE.Vector3(0, 0.13, 0);
function animate3D() {
  requestAnimationFrame(animate3D);
  if (waypointGroup.visible) {
    const s = 1.0 + 0.12 * Math.sin(performance.now() * 0.005);
    wpRing.scale.set(s, s, 1);
  }
  if (state.camMode === "follow") {
    controls.target.lerp(duckCenterThree, 0.15);
    const desired = duckCenterThree.clone().add(new THREE.Vector3(0.55, 0.28, 0.42));
    camera.position.lerp(desired, 0.08);
  } else if (state.camMode === "front") {
    controls.target.lerp(duckCenterThree, 0.2);
    camera.position.lerp(duckCenterThree.clone().add(new THREE.Vector3(0.55, 0.12, 0.0)), 0.12);
  } else if (state.camMode === "side") {
    controls.target.lerp(duckCenterThree, 0.2);
    camera.position.lerp(duckCenterThree.clone().add(new THREE.Vector3(0.0, 0.14, 0.60)), 0.12);
  }
  controls.update();
  renderer.render(scene, camera);
}

// ---------------------------------------------------------------------------
// 50 Hz Telemetry Oscilloscope
// ---------------------------------------------------------------------------
function drawScope() {
  const canvas = $("#scope-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = (canvas.width = canvas.clientWidth * (window.devicePixelRatio || 1));
  const h = (canvas.height = canvas.clientHeight * (window.devicePixelRatio || 1));
  ctx.clearRect(0, 0, w, h);

  const hist = state.scopeHistory;
  if (hist.length < 2) return;
  const maxPts = 220;

  // Faint horizontal guide lines
  ctx.strokeStyle = "rgba(255,255,255,0.06)";
  ctx.lineWidth = 1;
  for (const frac of [0.25, 0.5, 0.75]) {
    const y = h * frac;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  // XL330 0.65 Nm limit reference line (normalized against 0.80 Nm full scale)
  const limitY = h * (1 - 0.65 / 0.80);
  ctx.save();
  ctx.setLineDash([5, 5]);
  ctx.strokeStyle = "rgba(229,83,75,0.45)";
  ctx.beginPath();
  ctx.moveTo(0, limitY);
  ctx.lineTo(w, limitY);
  ctx.stroke();
  ctx.restore();

  const plotSeries = (getter, color, maxVal, minVal = 0) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8 * (window.devicePixelRatio || 1);
    ctx.beginPath();
    hist.forEach((pt, i) => {
      const x = (i / (maxPts - 1)) * w;
      const norm = Math.max(0, Math.min(1, (getter(pt) - minVal) / (maxVal - minVal)));
      const y = h * (1 - norm * 0.9 - 0.05);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };

  plotSeries((p) => p.tilt, "#e89b2d", 60, 0);
  plotSeries((p) => p.torque, "#e5534b", 0.80, 0);
  plotSeries((p) => p.vx, "#3fb97c", 0.55, -0.45);
}

// ---------------------------------------------------------------------------
// ToF Grid & Joint Bars Initialization + Live Update
// ---------------------------------------------------------------------------
function initSensorWidgets() {
  const tofGrid = $("#tof-grid");
  tofGrid.innerHTML = "";
  for (let i = 0; i < 64; i++) {
    const c = document.createElement("div");
    c.className = "tof-cell";
    c.textContent = "-";
    tofGrid.appendChild(c);
  }
}

function updateSensors(frame) {
  const cells = $("#tof-grid").children;
  let minD = 9.9;
  if (frame.tof && frame.tof.length === 8) {
    let idx = 0;
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const d = frame.tof[r][c];
        if (d < minD) minD = d;
        const cell = cells[idx++];
        if (!cell) continue;
        const prox = Math.max(0, Math.min(1, 1 - d / 2.5));
        const hue = Math.round(145 - prox * 145);
        cell.style.background = `hsl(${hue}, 62%, ${20 + prox * 26}%)`;
        cell.textContent = d.toFixed(1);
      }
    }
  }
  $("#tof-min-label").textContent = `min ${minD.toFixed(2)} m`;

  const jList = $("#joint-list");
  if (jList.children.length !== 14 && frame.joints) {
    jList.innerHTML = frame.joints
      .map(
        (j, i) => `
        <div class="joint-row" data-j="${i}">
          <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${j.name}</span>
          <div class="meter-bar"><div class="meter-fill" id="jbar-${i}" style="width:0%;"></div></div>
          <span id="jval-${i}" style="text-align:right;">0.00</span>
        </div>`
      )
      .join("");
  }
  if (frame.joints) {
    const limit = frame.max_torque_limit || 0.65;
    frame.joints.forEach((j, i) => {
      const pct = Math.min(100, (Math.abs(j.torque) / limit) * 100);
      const bar = $(`#jbar-${i}`);
      const val = $(`#jval-${i}`);
      if (bar) {
        bar.style.width = `${pct.toFixed(0)}%`;
        bar.className = "meter-fill " + (pct > 82 ? "danger" : pct > 55 ? "" : "ok");
      }
      if (val) val.textContent = `${j.torque >= 0 ? "+" : ""}${j.torque.toFixed(2)}`;
    });
  }
}

// ---------------------------------------------------------------------------
// Live 50 Hz WebSocket Loop
// ---------------------------------------------------------------------------
let ws = null;
function connectWs() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws/sim`);
  ws.onopen = () => {
    $("#ws-dot").className = "dot ok";
    $("#ws-label").textContent = "Live 50 Hz";
  };
  ws.onclose = () => {
    $("#ws-dot").className = "dot err";
    $("#ws-label").textContent = "Reconnecting";
    setTimeout(connectWs, 1200);
  };
  ws.onmessage = (ev) => {
    const frame = JSON.parse(ev.data);
    state.lastFrame = frame;
    applySimFrame(frame);
  };
}

let frameCounter = 0;
function applySimFrame(f) {
  frameCounter++;
  // Update 3D body poses
  if (f.bodies) {
    for (const b of f.bodies) {
      const grp = bodyGroups.get(b.name);
      if (!grp) continue;
      const p = mjPosToThree(b.pos);
      grp.position.copy(p);
      grp.quaternion.copy(mjQuatToThree(b.quat));
      if (b.name.includes("trunk") || b.name.includes("base")) {
        duckCenterThree.copy(p);
      }
    }
  }

  // Update waypoint beacon
  const wp = f.companion?.target_xy;
  if (wp && wp.length === 2) {
    waypointGroup.visible = true;
    waypointGroup.position.set(wp[0], 0, -wp[1]);
  } else {
    waypointGroup.visible = false;
  }

  // Synthesize quack if sequence incremented
  const q = f.companion?.quack;
  if (q && q.seq > state.lastQuackSeq) {
    state.lastQuackSeq = q.seq;
    playQuack(q.style);
  }

  // Update oscilloscope history
  state.scopeHistory.push({
    tilt: f.tilt_deg || 0,
    torque: f.peak_torque_nm || 0,
    vx: f.lin_vel_body ? f.lin_vel_body[0] : 0,
  });
  if (state.scopeHistory.length > 220) state.scopeHistory.shift();

  // Throttle DOM updates slightly to ~15 Hz while 3D stays 50 Hz
  if (frameCounter % 3 !== 0) return;

  $("#side-clock").textContent = `${f.sim_time.toFixed(1)}s`;
  $("#side-policy").textContent = f.policy_bundle || f.policy;
  $("#side-emotion").textContent = f.s0?.emotion || "neutral";
  $("#top-tilt").textContent = `${f.tilt_deg.toFixed(1)}°`;
  $("#top-torque").textContent = `${f.peak_torque_nm.toFixed(2)} Nm`;
  $("#top-vx").textContent = `${(f.lin_vel_body?.[0] || 0).toFixed(2)} m/s`;
  $("#top-vin").textContent = `${f.vin_eff.toFixed(2)} V`;
  $("#hud-mode-pill").textContent = `${f.policy_bundle} · ${f.policy_mode}`;
  const fc = f.foot_contacts || [true, true];
  $("#hud-feet-pill").textContent = `L${fc[0] ? "●" : "○"} R${fc[1] ? "●" : "○"}`;
  if (f.duck_pos_xy) {
    $("#hud-pos-label").textContent = `xy (${f.duck_pos_xy[0].toFixed(2)}, ${f.duck_pos_xy[1].toFixed(2)}) · z ${f.trunk_z.toFixed(3)} m`;
  }

  // S0 gauges
  if (f.s0) {
    $("#s0-gate-val").textContent = f.s0.gate.toFixed(2);
    $("#s0-gate-bar").style.width = `${Math.round(f.s0.gate * 100)}%`;
    $("#s0-beak-val").textContent = f.s0.beak.toFixed(2);
    $("#s0-beak-bar").style.width = `${Math.round(f.s0.beak * 100)}%`;
    $$(".emo-btn").forEach((b) => b.classList.toggle("active", b.dataset.emo === f.s0.emotion));
  }

  // Companion live vitals sync
  if (f.companion?.vitals) {
    updateVitalsUI(f.companion.vitals, f.companion.active_trick, f.companion.target_xy);
  }

  if (state.view === "sim") {
    drawScope();
    updateSensors(f);
  }
}

// ---------------------------------------------------------------------------
// S0 Emotions Deck
// ---------------------------------------------------------------------------
async function loadEmotions() {
  state.emotions = await apiJson("/api/s0/emotions");
  const grid = $("#emotion-grid");
  grid.innerHTML = state.emotions
    .map(
      (e) => `<button class="emo-btn ${e.name === "neutral" ? "active" : ""}" data-emo="${e.name}" title="${e.category} · ${e.duration_s}s">${e.name}</button>`
    )
    .join("");
  grid.addEventListener("click", async (ev) => {
    const btn = ev.target.closest(".emo-btn");
    if (!btn) return;
    try {
      await apiJson("/api/s0/emotion", {
        method: "POST",
        body: JSON.stringify({ emotion: btn.dataset.emo }),
      });
      showToast(`Emotion: ${btn.dataset.emo}`);
    } catch (e) {
      showToast(e.message);
    }
  });
}

// ---------------------------------------------------------------------------
// Autonomous Companion Console
// ---------------------------------------------------------------------------
function updateVitalsUI(v, activeTrick, targetXy) {
  const setBar = (id, val) => {
    const pct = Math.round(val * 100);
    const lbl = $(`#vit-${id}-v`);
    const bar = $(`#vit-${id}-bar`);
    if (lbl) lbl.textContent = `${pct}%`;
    if (bar) bar.style.width = `${pct}%`;
  };
  setBar("energy", v.energy);
  setBar("curiosity", v.curiosity);
  setBar("affection", v.affection);
  setBar("playfulness", v.playfulness);

  $("#badge-companion-mode").textContent = v.autonomous_enabled ? "Auto" : "Manual";
  $("#comp-kpi-mode").textContent = v.autonomous_enabled ? "Autonomous" : "Manual";
  $("#comp-kpi-goal").textContent = v.active_goal || "idle";
  $("#comp-kpi-trick").textContent = activeTrick ? `Trick: ${activeTrick}` : "Base: s0-colab";
  $("#comp-kpi-mood").textContent = v.mood || "neutral";
  $("#comp-kpi-interactions").textContent = `${v.interactions_count} interactions · ${v.tricks_performed} tricks`;
  $("#comp-kpi-target").textContent = targetXy ? `(${targetXy[0].toFixed(2)}, ${targetXy[1].toFixed(2)})` : "None";
  const btnAuto = $("#btn-comp-auto");
  if (btnAuto) {
    btnAuto.textContent = v.autonomous_enabled ? "Disable Autonomous" : "Enable Autonomous";
    btnAuto.className = v.autonomous_enabled ? "btn btn-sm btn-ok" : "btn btn-sm btn-primary";
  }
}

function renderCompanionState(comp) {
  state.companion = comp;
  updateVitalsUI(comp.vitals, comp.active_trick, comp.target_xy);
  $("#comp-kpi-director").textContent = comp.llm_enabled
    ? "LLMDirector (connected)"
    : "RuleBasedDirector (offline)";

  const chatBox = $("#comp-chat-box");
  if (!comp.chat || comp.chat.length === 0) {
    chatBox.innerHTML = `<div style="color:var(--text-dim);font-size:12.5px;">Say hello or click a quick command chip above. Margot responds with S0 emotions, walking commands, and trick hot-swaps.</div>`;
  } else {
    chatBox.innerHTML = comp.chat
      .map((m) => {
        let html = "";
        if (m.user) {
          html += `<div class="chat-msg user"><div class="chat-bubble">${escapeHtml(m.user)}</div><div class="chat-meta">${m.source}</div></div>`;
        }
        if (m.duck) {
          const tags = [m.emotion && `emo:${m.emotion}`, m.trick && `trick:${m.trick}`].filter(Boolean).join(" · ");
          html += `<div class="chat-msg duck"><div class="chat-bubble">${escapeHtml(m.duck)}</div><div class="chat-meta">Margot ${tags ? "· " + tags : ""}</div></div>`;
        }
        return html;
      })
      .join("");
    chatBox.scrollTop = chatBox.scrollHeight;
  }

  const feed = $("#comp-decision-feed");
  if (!comp.decisions || comp.decisions.length === 0) {
    feed.innerHTML = `<div style="color:var(--text-dim);font-size:12px;">No companion decisions logged yet.</div>`;
  } else {
    feed.innerHTML = comp.decisions
      .map(
        (d) => `
      <div class="decision-item">
        <div>
          <strong>${escapeHtml(d.goal)}</strong>
          <span class="badge badge-neutral" style="margin-left:6px;">${escapeHtml(d.source)}</span>
          <div style="color:var(--text-muted);font-size:11.5px;margin-top:2px;">${escapeHtml(d.reason || "")}</div>
        </div>
        <div style="text-align:right;font-family:var(--font-mono);font-size:11px;color:var(--accent-hover);white-space:nowrap;">
          ${d.emotion ? `emo=${escapeHtml(d.emotion)}` : ""}${d.trick ? `<br/>trick=${escapeHtml(d.trick)}` : ""}
        </div>
      </div>`
      )
      .join("");
  }
}

async function refreshCompanion() {
  const comp = await apiJson("/api/companion/state");
  renderCompanionState(comp);
}

async function sendCompanionChat(message, source = "chat") {
  if (!message.trim()) return;
  try {
    const res = await apiJson("/api/companion/chat", {
      method: "POST",
      body: JSON.stringify({ message, source }),
    });
    renderCompanionState(res.state);
    if (res.directive?.quack) playQuack(res.directive.quack);
  } catch (e) {
    showToast(`Companion error: ${e.message}`);
  }
}

// ---------------------------------------------------------------------------
// Policy Library & Side-by-Side Comparison
// ---------------------------------------------------------------------------
async function loadPolicyCatalog() {
  state.catalog = await apiJson("/api/policies/catalog");
  $("#badge-policies").textContent = String(state.catalog.length);

  // Populate simulator hot-swap select & hardware deploy select
  const opts = state.catalog
    .map((p) => `<option value="${escapeAttr(p.onnx_path)}">[${p.group}] ${escapeHtml(p.name)} (${p.obs_dim}D→${p.action_dim}D)</option>`)
    .join("");
  $("#policy-select").innerHTML = opts;
  $("#hw-policy").innerHTML = opts;
  renderPolicyCatalog();
}

function verdictBadge(v) {
  if (v === "PASS") return `<span class="badge badge-pass">PASS</span>`;
  if (v === "BASELINE") return `<span class="badge badge-neutral">BASELINE</span>`;
  if (v === "FAIL") return `<span class="badge badge-fail">FAIL</span>`;
  return `<span class="badge badge-warn">${escapeHtml(v || "LOCAL")}</span>`;
}

function renderPolicyCatalog() {
  const filtered = state.catalog.filter(
    (p) => state.policyFilter === "all" || p.group === state.policyFilter
  );
  const grid = $("#policy-grid");
  grid.innerHTML = filtered
    .map((p) => {
      const ev = p.eval || {};
      const metricA = ev.type === "s0" ? `Stand ${ev.standing_pass} · Walk ${ev.walking_pass}` : ev.survival_rate != null ? `${Math.round(ev.survival_rate * 100)}% surv` : "Not eval'd";
      const metricB = ev.max_torque_nm != null ? `${ev.max_torque_nm} Nm` : ev.peak_torque_nm != null ? `${ev.peak_torque_nm} Nm` : "—";
      const metricC = ev.mean_leg_rmse_rad != null ? `${ev.mean_leg_rmse_rad} rad` : ev.mean_vel_rmse != null ? `${ev.mean_vel_rmse} m/s` : "—";
      const mediaHtml = p.preview_mp4
        ? `<video src="${p.preview_mp4}" controls muted loop playsinline preload="metadata"></video>`
        : p.contact_sheet
        ? `<img src="${p.contact_sheet}" alt="${escapeAttr(p.name)} contact sheet" />`
        : `<div class="policy-media-placeholder">${p.obs_dim}D → ${p.action_dim}D · ${p.size_kb} KB</div>`;

      return `
      <article class="policy-card">
        <div class="policy-media">${mediaHtml}</div>
        <div class="policy-body">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
            <strong style="font-family:var(--font-display);font-size:14.5px;">${escapeHtml(p.name)}</strong>
            ${verdictBadge(ev.verdict)}
          </div>
          <div style="font-size:12px;color:var(--text-muted);">${escapeHtml(p.description || "")}</div>
          <div class="meta-grid">
            <div class="meta-cell"><span>Contract</span>${p.obs_dim}D → ${p.action_dim}D (${p.slot})</div>
            <div class="meta-cell"><span>BAM M6 Result</span>${metricA}</div>
            <div class="meta-cell"><span>Peak Torque</span>${metricB} / 0.65 Nm</div>
            <div class="meta-cell"><span>Tracking / Size</span>${metricC} · ${p.size_kb} KB</div>
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:auto;">
            <button class="btn btn-primary btn-xs" data-load-pol="${escapeAttr(p.onnx_path)}">Load in 3D Sim</button>
            ${p.contact_sheet ? `<button class="btn btn-xs" data-sheet="${escapeAttr(p.contact_sheet)}" data-sheet-name="${escapeAttr(p.name)}">Contact Sheet</button>` : ""}
            ${!p.is_s0 ? `<button class="btn btn-xs" data-eval-pol="${escapeAttr(p.onnx_path)}" data-eval-name="${escapeAttr(p.name)}">Run BAM Eval</button>` : ""}
            <button class="btn btn-xs" data-copy="${escapeAttr(p.deploy_cmd)}">Copy Deploy</button>
          </div>
        </div>
      </article>`;
    })
    .join("");

  // Populate comparison table for custom bundles
  const tbody = $("#policy-compare-table tbody");
  const customs = state.catalog.filter((p) => p.group === "custom");
  tbody.innerHTML = customs
    .map((p) => {
      const ev = p.eval || {};
      const surv = ev.type === "s0" ? `S ${ev.standing_pass} / W ${ev.walking_pass}` : ev.survival_rate != null ? `${Math.round(ev.survival_rate * 100)}%` : "—";
      const tau = ev.max_torque_nm ?? ev.peak_torque_nm ?? "—";
      const az = ev.max_impact_az ?? ev.peak_impact_az ?? "—";
      const rmse = ev.mean_leg_rmse_rad != null ? `leg ${ev.mean_leg_rmse_rad} rad` : ev.mean_vel_rmse != null ? `vel ${ev.mean_vel_rmse} m/s` : "—";
      return `
      <tr>
        <td>${escapeHtml(p.name)}</td>
        <td>${p.obs_dim}D→${p.action_dim}D</td>
        <td>${verdictBadge(ev.verdict)}</td>
        <td>${surv}</td>
        <td>${tau} Nm</td>
        <td>${az} m/s²</td>
        <td>${rmse}</td>
        <td>${p.size_kb} KB</td>
      </tr>`;
    })
    .join("");
}

async function runLiveBamEval(onnxPath, name) {
  showToast(`Starting BAM M6 quick eval on ${name}...`);
  try {
    const job = await apiJson("/api/eval/run", {
      method: "POST",
      body: JSON.stringify({ onnx_path: onnxPath, suite: "quick", backlash: true }),
    });
    const poll = setInterval(async () => {
      const st = await apiJson(`/api/eval/jobs/${job.job_id}`);
      if (st.status === "completed") {
        clearInterval(poll);
        const rep = st.result;
        openModal(
          `BAM M6 Live Eval — ${name}`,
          `<div style="margin-bottom:10px;">Verdict: ${verdictBadge(rep.verdict)} · Suite: <code>${rep.suite}</code></div>
           <div class="code-block">${escapeHtml(JSON.stringify(rep.safety_gates, null, 2))}</div>
           <div class="code-block" style="margin-top:10px;">${escapeHtml(JSON.stringify(rep.scenarios, null, 2))}</div>`
        );
      } else if (st.status === "failed") {
        clearInterval(poll);
        showToast(`Eval failed: ${st.error}`);
      }
    }, 1500);
  } catch (e) {
    showToast(`Eval error: ${e.message}`);
  }
}

// ---------------------------------------------------------------------------
// Training Runs & Interactive SVG Learning Curve Explorer
// ---------------------------------------------------------------------------
async function loadRunsAndSkills() {
  const [runs, skills] = await Promise.all([apiJson("/api/runs/all"), apiJson("/api/skills")]);
  state.runs = runs;
  state.skills = skills;
  $("#badge-runs").textContent = String(runs.length);

  // Skills launcher dropdown
  $("#tr-skill").innerHTML = skills
    .map((s) => `<option value="${escapeAttr(s.name)}">${escapeHtml(s.name)} — ${escapeHtml(s.title)}</option>`)
    .join("");
  updateTrainCommand();

  renderRunsTable();
  const withMetrics = runs.find((r) => r.has_metrics);
  if (withMetrics && !state.selectedRun) {
    selectRun(withMetrics.run_name);
  }
}

function renderRunsTable() {
  const tbody = $("#runs-table tbody");
  tbody.innerHTML = state.runs
    .map((r) => {
      const stepsStr = r.total_steps ? `${(r.total_steps / 1e6).toFixed(2)}M` : "—";
      const rewStr = r.ep_rew_mean != null ? Number(r.ep_rew_mean).toFixed(2) : "—";
      const stdBc = r.bc_loss != null ? `bc ${Number(r.bc_loss).toFixed(4)}` : r.policy_std != null ? `σ ${Number(r.policy_std).toFixed(3)}` : "—";
      const spsStr = r.steps_per_sec ? `${Math.round(r.steps_per_sec).toLocaleString()}` : "—";
      const ckpts = (r.checkpoints || []).join(", ") || "—";
      const sel = state.selectedRun === r.run_name ? "selected" : "";
      return `
      <tr class="${sel}" data-run="${escapeAttr(r.run_name)}" style="cursor:pointer;">
        <td>${escapeHtml(r.run_name)} ${r.has_metrics ? `<span class="badge badge-pass">curve</span>` : ""}</td>
        <td>${escapeHtml(r.task || "")}</td>
        <td>${escapeHtml(String(r.gpu || "").split(",")[0])}</td>
        <td>${stepsStr}</td>
        <td>${rewStr}</td>
        <td>${stdBc}</td>
        <td>${spsStr}</td>
        <td>${escapeHtml(ckpts)}</td>
      </tr>`;
    })
    .join("");
}

async function selectRun(runName) {
  state.selectedRun = runName;
  renderRunsTable();
  $("#chart-title").textContent = `Learning Curve — ${runName}`;
  const rows = await apiJson(`/api/runs/${encodeURIComponent(runName)}/metrics`);
  state.runMetrics = rows;
  drawLearningCurve();
}

function drawLearningCurve() {
  const svg = $("#learning-svg");
  const metricKey = $("#chart-metric-select").value;
  const rows = state.runMetrics.filter((r) => typeof r[metricKey] === "number" && Number.isFinite(r[metricKey]));
  if (rows.length < 2) {
    svg.innerHTML = `<text x="450" y="130" fill="#6f7887" font-family="JetBrains Mono" font-size="13" text-anchor="middle">No '${metricKey}' series logged for ${state.selectedRun || "this run"}.</text>`;
    $("#chart-summary").textContent = `Available keys: ${
      state.runMetrics[0] ? Object.keys(state.runMetrics[0]).join(", ") : "none (summary-only checkpoint)"
    }`;
    return;
  }
  const W = 900, H = 250, padL = 62, padR = 20, padT = 18, padB = 30;
  const xs = rows.map((r, i) => r.step ?? r.total_timesteps ?? r.iteration ?? i);
  const ys = rows.map((r) => r[metricKey]);
  const xMin = Math.min(...xs), xMax = Math.max(...xs) || 1;
  const yMin = Math.min(...ys), yMax = Math.max(...ys);
  const ySpan = yMax - yMin || 1;
  const mapX = (x) => padL + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * (W - padL - padR);
  const mapY = (y) => padT + (1 - (y - yMin) / ySpan) * (H - padT - padB);

  const pts = rows.map((r, i) => `${mapX(xs[i]).toFixed(1)},${mapY(ys[i]).toFixed(1)}`).join(" ");
  const areaPts = `${mapX(xs[0]).toFixed(1)},${H - padB} ${pts} ${mapX(xs[xs.length - 1]).toFixed(1)},${H - padB}`;

  let gridHtml = "";
  for (let i = 0; i <= 4; i++) {
    const v = yMin + (ySpan * i) / 4;
    const y = mapY(v);
    gridHtml += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#232830" stroke-width="1" />`;
    gridHtml += `<text x="${padL - 8}" y="${y + 4}" fill="#6f7887" font-family="JetBrains Mono" font-size="10.5" text-anchor="end">${v.toFixed(Math.abs(v) < 10 ? 3 : 1)}</text>`;
  }

  svg.innerHTML = `
    <defs>
      <linearGradient id="curveFill" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#e89b2d" stop-opacity="0.28" />
        <stop offset="100%" stop-color="#e89b2d" stop-opacity="0.01" />
      </linearGradient>
    </defs>
    ${gridHtml}
    <polygon points="${areaPts}" fill="url(#curveFill)" />
    <polyline points="${pts}" fill="none" stroke="#e89b2d" stroke-width="2.2" />
    <text x="${padL}" y="${H - 8}" fill="#6f7887" font-family="JetBrains Mono" font-size="10.5">${xMin.toLocaleString()}</text>
    <text x="${W - padR}" y="${H - 8}" fill="#6f7887" font-family="JetBrains Mono" font-size="10.5" text-anchor="end">${xMax.toLocaleString()} steps</text>
  `;
  const first = ys[0], last = ys[ys.length - 1];
  $("#chart-summary").textContent = `${rows.length} points · start ${first.toFixed(4)} → final ${last.toFixed(4)} · min ${yMin.toFixed(4)} · max ${yMax.toFixed(4)}`;
}

async function updateTrainCommand() {
  const skill = $("#tr-skill").value || "one_leg";
  const target = $("#tr-target").value;
  const gpu = $("#tr-gpu").value;
  const iterations = Number($("#tr-iters").value) || 500;
  try {
    const res = await apiJson("/api/training/command", {
      method: "POST",
      body: JSON.stringify({ skill, target, gpu, iterations, num_envs: 2048 }),
    });
    $("#tr-cmd-out").textContent = res.command;
    const sk = state.skills.find((s) => s.name === skill);
    if (sk) {
      $("#tr-skill-meta").textContent = `${sk.manifest_kind} · symmetry=${sk.use_symmetry ? "ON" : "OFF"} · ${Object.keys(sk.reward_weights).length} reward terms`;
    }
  } catch (_) {}
}

// ---------------------------------------------------------------------------
// Hardware & Deployment View
// ---------------------------------------------------------------------------
async function loadHardware() {
  const hw = await apiJson("/api/hardware/status");
  $("#badge-hw").textContent = hw.robotd_socket.connected ? "Robot" : hw.duck_sim_socket.connected ? "duck-sim" : "Ready";
  $("#hw-kpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Real MicroDuck robotd</div>
      <div class="kpi-value" style="color:${hw.robotd_socket.connected ? "var(--ok)" : "var(--text-muted)"};">${hw.robotd_socket.connected ? "Connected" : "Offline"}</div>
      <div class="kpi-sub">${escapeHtml(hw.robotd_socket.path)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Official duck-sim</div>
      <div class="kpi-value" style="color:${hw.duck_sim_socket.connected ? "var(--ok)" : "var(--text-muted)"};">${hw.duck_sim_socket.connected ? "Connected" : "Idle"}</div>
      <div class="kpi-sub">${escapeHtml(hw.duck_sim_socket.path)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Custom Policy Bundles</div>
      <div class="kpi-value">${hw.custom_bundles_ready}</div>
      <div class="kpi-sub">S0 Student: ${hw.s0_ready ? "Ready" : "Missing"} · Refs: ${hw.s0_refs_present ? "84 takes" : "Missing"}</div>
    </div>`;
}

// ---------------------------------------------------------------------------
// Modal & Utilities
// ---------------------------------------------------------------------------
function openModal(title, html) {
  $("#modal-title").textContent = title;
  $("#modal-content").innerHTML = html;
  $("#modal-backdrop").classList.add("open");
}

function closeModal() {
  $("#modal-backdrop").classList.remove("open");
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function escapeAttr(s) {
  return escapeHtml(s);
}

// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------
function wireUI() {
  // Primary sidebar navigation
  const viewTitles = {
    sim: "3D Simulation & Telemetry",
    companion: "Autonomous Companion Console",
    policies: "Policy Library & Safety Inspector",
    training: "Training Jobs & Learning Curves",
    hardware: "Hardware & Deployment Readiness",
  };
  $$(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const v = btn.dataset.view;
      state.view = v;
      $$(".nav-btn").forEach((b) => b.classList.toggle("active", b === btn));
      $$(".view-panel").forEach((p) => p.classList.toggle("active", p.id === `view-${v}`));
      $("#topbar-title").textContent = viewTitles[v] || "MargotDuck Hub";
      if (v === "sim") setTimeout(resizeViewport, 20);
      if (v === "companion") refreshCompanion();
      if (v === "policies") loadPolicyCatalog();
      if (v === "training") loadRunsAndSkills();
      if (v === "hardware") loadHardware();
    });
  });

  // Dock tabs
  $$(".dock-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      $$(".dock-tab").forEach((t) => t.classList.toggle("active", t === tab));
      $$(".dock-pane").forEach((p) => p.classList.toggle("active", p.id === `dock-${tab.dataset.dock}`));
    });
  });

  // Camera buttons
  $$("[data-cam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.camMode = btn.dataset.cam;
      $$("[data-cam]").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  // Waypoint click mode
  $("#btn-waypoint-mode").addEventListener("click", (ev) => {
    state.waypointMode = !state.waypointMode;
    ev.target.classList.toggle("active", state.waypointMode);
    ev.target.textContent = `Click-to-Follow: ${state.waypointMode ? "On" : "Off"}`;
    if (state.waypointMode) showToast("Click anywhere on the 3D floor to send Margot there");
  });

  // WebM canvas recording
  $("#btn-record-canvas").addEventListener("click", (ev) => {
    if (state.recorder && state.recorder.state === "recording") {
      state.recorder.stop();
      ev.target.textContent = "Record WebM";
      ev.target.classList.remove("active");
      return;
    }
    try {
      const stream = viewportCanvas.captureStream(30);
      state.recordedChunks = [];
      state.recorder = new MediaRecorder(stream, { mimeType: "video/webm" });
      state.recorder.ondataavailable = (e) => {
        if (e.data.size > 0) state.recordedChunks.push(e.data);
      };
      state.recorder.onstop = () => {
        const blob = new Blob(state.recordedChunks, { type: "video/webm" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `margot-sim-${Date.now()}.webm`;
        a.click();
        showToast("Saved WebM recording");
      };
      state.recorder.start();
      ev.target.textContent = "Stop Recording";
      ev.target.classList.add("active");
      showToast("Recording 3D viewport...");
    } catch (e) {
      showToast(`Recording unavailable: ${e.message}`);
    }
  });

  // Topbar audio / pause / reset
  $("#btn-audio-toggle").addEventListener("click", (ev) => {
    state.audioEnabled = !state.audioEnabled;
    ev.target.textContent = `Quack Audio: ${state.audioEnabled ? "On" : "Off"}`;
    if (state.audioEnabled) playQuack("happy");
  });

  $("#btn-pause-sim").addEventListener("click", async (ev) => {
    state.paused = !state.paused;
    await apiJson("/api/sim/pause", { method: "POST", body: JSON.stringify({ paused: state.paused }) });
    ev.target.textContent = state.paused ? "Resume" : "Pause";
  });

  $("#btn-quick-reset").addEventListener("click", async () => {
    await apiJson("/api/reset", { method: "POST", body: JSON.stringify({ spawn_mode: "standing" }) });
    showToast("Reset to standing pose");
  });

  // Policy load
  $("#btn-load-policy").addEventListener("click", async () => {
    const path = $("#policy-select").value;
    if (!path) return;
    try {
      await apiJson("/api/policy/load", { method: "POST", body: JSON.stringify({ path }) });
      showToast(`Loaded ${path.split("/").slice(-2).join("/")}`);
    } catch (e) {
      showToast(e.message);
    }
  });
  $("#btn-refresh-policies").addEventListener("click", loadPolicyCatalog);

  // Teleop sliders
  const pushTwist = async () => {
    const vx = parseFloat($("#sl-vx").value);
    const vy = parseFloat($("#sl-vy").value);
    const vyaw = parseFloat($("#sl-vyaw").value);
    $("#out-vx").textContent = vx.toFixed(2);
    $("#out-vy").textContent = vy.toFixed(2);
    $("#out-vyaw").textContent = vyaw.toFixed(2);
    await apiJson("/api/command", { method: "POST", body: JSON.stringify({ vx, vy, vyaw }) });
  };
  ["#sl-vx", "#sl-vy", "#sl-vyaw"].forEach((s) => $(s).addEventListener("input", pushTwist));
  $("#btn-zero-twist").addEventListener("click", () => {
    $("#sl-vx").value = 0;
    $("#sl-vy").value = 0;
    $("#sl-vyaw").value = 0;
    pushTwist();
  });

  // WASD teleop keyboard shortcuts (ignored while typing in inputs)
  window.addEventListener("keydown", (ev) => {
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
    const k = ev.key.toLowerCase();
    if (k === "w") { $("#sl-vx").value = 0.28; pushTwist(); }
    else if (k === "s") { $("#sl-vx").value = -0.22; pushTwist(); }
    else if (k === "a") { $("#sl-vyaw").value = 0.70; pushTwist(); }
    else if (k === "d") { $("#sl-vyaw").value = -0.70; pushTwist(); }
    else if (k === " ") {
      ev.preventDefault();
      $("#sl-vx").value = 0; $("#sl-vy").value = 0; $("#sl-vyaw").value = 0;
      pushTwist();
    }
  });

  // Disturbance shoves & forced spawns
  $("#btn-push-side").addEventListener("click", () =>
    apiJson("/api/push", { method: "POST", body: JSON.stringify({ dvx: 0.08, dvy: 0.25 }) })
  );
  $("#btn-push-hard").addEventListener("click", () =>
    apiJson("/api/push", { method: "POST", body: JSON.stringify({ dvx: 0.22, dvy: 0.40 }) })
  );
  $$("[data-spawn]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await apiJson("/api/reset", {
        method: "POST",
        body: JSON.stringify({
          spawn_mode: btn.dataset.spawn,
          backlash: $("#chk-backlash").checked,
          vin: parseFloat($("#sl-vin").value),
        }),
      });
      showToast(`Spawned: ${btn.dataset.spawn}`);
    });
  });

  // Backlash & Voltage
  $("#chk-backlash").addEventListener("change", () =>
    apiJson("/api/reset", { method: "POST", body: JSON.stringify({ spawn_mode: "standing", backlash: $("#chk-backlash").checked }) })
  );
  $("#sl-vin").addEventListener("change", () => {
    const v = parseFloat($("#sl-vin").value);
    $("#out-vin").textContent = `${v.toFixed(1)}V`;
    apiJson("/api/reset", { method: "POST", body: JSON.stringify({ spawn_mode: "standing", vin: v }) });
  });

  // Companion console actions
  $("#btn-comp-auto").addEventListener("click", async () => {
    const cur = Boolean(state.companion?.vitals?.autonomous_enabled);
    const comp = await apiJson("/api/companion/toggle", {
      method: "POST",
      body: JSON.stringify({ enabled: !cur }),
    });
    renderCompanionState(comp);
    showToast(!cur ? "Autonomous companion active" : "Switched to manual mode");
  });

  $$("[data-interact]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const res = await apiJson("/api/companion/interact", {
        method: "POST",
        body: JSON.stringify({ kind: btn.dataset.interact }),
      });
      renderCompanionState(res.state);
      if (res.directive?.quack) playQuack(res.directive.quack);
    });
  });

  $("#btn-target-ahead").addEventListener("click", async () => {
    const comp = await apiJson("/api/companion/target", {
      method: "POST",
      body: JSON.stringify({ x: 1.2, y: 0.0 }),
    });
    renderCompanionState(comp);
    showToast("Margot is walking to (1.2, 0.0)");
  });
  $("#btn-target-clear").addEventListener("click", async () => {
    const comp = await apiJson("/api/companion/target", {
      method: "POST",
      body: JSON.stringify({ x: null, y: null }),
    });
    renderCompanionState(comp);
  });

  $("#comp-chat-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const inp = $("#comp-chat-input");
    const msg = inp.value;
    inp.value = "";
    sendCompanionChat(msg, "chat");
  });

  $$("[data-prompt]").forEach((btn) => {
    btn.addEventListener("click", () => sendCompanionChat(btn.dataset.prompt, "chat"));
  });

  // Web Speech API Microphone
  $("#btn-voice-mic").addEventListener("click", () => {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      showToast("Browser SpeechRecognition not available; type in the chat box");
      return;
    }
    const rec = new SR();
    rec.lang = "en-US";
    rec.interimResults = false;
    $("#btn-voice-mic").textContent = "Listening...";
    rec.onresult = (ev) => {
      const transcript = ev.results[0][0].transcript;
      $("#btn-voice-mic").textContent = "Hold / Click Mic";
      sendCompanionChat(transcript, "voice");
    };
    rec.onerror = () => { $("#btn-voice-mic").textContent = "Hold / Click Mic"; };
    rec.onend = () => { $("#btn-voice-mic").textContent = "Hold / Click Mic"; };
    rec.start();
  });

  // Policy catalog events
  $$("[data-pol-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.policyFilter = btn.dataset.polFilter;
      $$("[data-pol-filter]").forEach((b) => {
        b.classList.toggle("btn-primary", b === btn);
      });
      renderPolicyCatalog();
    });
  });
  $("#btn-reload-catalog").addEventListener("click", loadPolicyCatalog);

  $("#policy-grid").addEventListener("click", async (ev) => {
    const loadBtn = ev.target.closest("[data-load-pol]");
    if (loadBtn) {
      const p = loadBtn.dataset.loadPol;
      await apiJson("/api/policy/load", { method: "POST", body: JSON.stringify({ path: p }) });
      $("#policy-select").value = p;
      $("#nav-sim").click();
      showToast("Policy hot-swapped into live 3D simulation");
      return;
    }
    const sheetBtn = ev.target.closest("[data-sheet]");
    if (sheetBtn) {
      openModal(
        `Contact Sheet — ${sheetBtn.dataset.sheetName}`,
        `<img src="${sheetBtn.dataset.sheet}" style="width:100%;border-radius:8px;border:1px solid var(--border);" />`
      );
      return;
    }
    const evalBtn = ev.target.closest("[data-eval-pol]");
    if (evalBtn) {
      runLiveBamEval(evalBtn.dataset.evalPol, evalBtn.dataset.evalName);
      return;
    }
    const copyBtn = ev.target.closest("[data-copy]");
    if (copyBtn) {
      navigator.clipboard?.writeText(copyBtn.dataset.copy);
      showToast("Copied hardware command to clipboard");
    }
  });

  // Training view events
  $("#btn-reload-runs").addEventListener("click", loadRunsAndSkills);
  $("#runs-table tbody").addEventListener("click", (ev) => {
    const tr = ev.target.closest("tr[data-run]");
    if (tr) selectRun(tr.dataset.run);
  });
  $("#chart-metric-select").addEventListener("change", drawLearningCurve);
  ["#tr-skill", "#tr-target", "#tr-gpu", "#tr-iters"].forEach((s) => $(s).addEventListener("change", updateTrainCommand));
  $("#btn-copy-train-cmd").addEventListener("click", () => {
    navigator.clipboard?.writeText($("#tr-cmd-out").textContent);
    showToast("Copied training command");
  });

  // Hardware dry-deploy validator
  $("#btn-hw-dryrun").addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/hardware/dry-deploy", {
        method: "POST",
        body: JSON.stringify({
          onnx_path: $("#hw-policy").value,
          host: $("#hw-host").value,
          slot: $("#hw-slot").value,
        }),
      });
      $("#hw-dryrun-out").textContent = `${res.output}\n\nRollback:\n  ${res.rollback_cmd}`;
      showToast("ONNX contract validated for hardware deploy");
    } catch (e) {
      $("#hw-dryrun-out").textContent = `Validation refused deploy:\n${e.message}`;
      showToast("Contract validation failed");
    }
  });

  // Modal close
  $("#modal-close").addEventListener("click", closeModal);
  $("#modal-backdrop").addEventListener("click", (ev) => {
    if (ev.target === $("#modal-backdrop")) closeModal();
  });
}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
async function boot() {
  wireUI();
  initSensorWidgets();
  resizeViewport();
  animate3D();
  await Promise.all([
    loadEmotions(),
    loadPolicyCatalog(),
    loadRunsAndSkills(),
    loadHardware(),
  ]);
  await initRobotMeshes();
  connectWs();
}

boot().catch((e) => console.error("MargotDuck Hub boot error:", e));
