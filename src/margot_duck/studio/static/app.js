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
  vis: {
    contacts: true,
    com: true,
    axes: false,
    collisions: false,
    xray: false,
    wireframe: false,
    tof: false,
    trail: true,
  },
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function showToast(msg) {
  const el = $("#toast");
  if (!el) return;
  el.textContent = msg;
  const supportsPopover = typeof el.showPopover === "function";
  if (supportsPopover) {
    if (!el.matches(":popover-open")) el.showPopover();
  } else {
    el.classList.add("show");
  }
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => {
    if (supportsPopover) {
      if (el.matches(":popover-open")) el.hidePopover();
    } else {
      el.classList.remove("show");
    }
  }, 2600);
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
const visualMaterials = [];
const collisionMeshes = [];

function mjPosToThree(p) {
  return new THREE.Vector3(p[0], p[2], -p[1]);
}
function mjVecToThree(v) {
  return new THREE.Vector3(v[0], v[2], -v[1]);
}
const Z_TO_Y = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2);
function mjQuatToThree(q) {
  // MuJoCo wxyz -> Three xyzw
  const qMj = new THREE.Quaternion(q[1], q[2], q[3], q[0]);
  return Z_TO_Y.clone().multiply(qMj);
}

// --- Pooled 60 FPS MuJoCo Physics Visualization Primitives ---
// 1. Contact Points + GRF Arrows
const contactOverlayGroup = new THREE.Group();
scene.add(contactOverlayGroup);
const contactPool = [];
for (let i = 0; i < 24; i++) {
  const disc = new THREE.Mesh(
    new THREE.CylinderGeometry(0.011, 0.011, 0.003, 14),
    new THREE.MeshBasicMaterial({ color: 0x3fb97c })
  );
  const arrow = new THREE.ArrowHelper(
    new THREE.Vector3(0, 1, 0),
    new THREE.Vector3(0, 0, 0),
    0.1,
    0xe89b2d,
    0.022,
    0.014
  );
  disc.visible = false;
  arrow.visible = false;
  contactOverlayGroup.add(disc, arrow);
  contactPool.push({ disc, arrow });
}

// 2. Center of Mass Sphere + Plumb Line + Support Polygon
const comGroup = new THREE.Group();
scene.add(comGroup);
const comSphere = new THREE.Mesh(
  new THREE.SphereGeometry(0.018, 18, 18),
  new THREE.MeshStandardMaterial({ color: 0xe89b2d, emissive: 0xe89b2d, emissiveIntensity: 0.45, roughness: 0.3 })
);
const comFloorRing = new THREE.Mesh(
  new THREE.RingGeometry(0.012, 0.020, 24),
  new THREE.MeshBasicMaterial({ color: 0x3fb97c, side: THREE.DoubleSide })
);
comFloorRing.rotation.x = -Math.PI / 2;
comFloorRing.position.y = 0.002;
const comPlumbGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 0.14, 0)]);
const comPlumbLine = new THREE.Line(
  comPlumbGeo,
  new THREE.LineBasicMaterial({ color: 0xe89b2d, transparent: true, opacity: 0.85 })
);
const supportPolyGeo = new THREE.BufferGeometry().setFromPoints([
  new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(),
]);
const supportPolyLine = new THREE.Line(
  supportPolyGeo,
  new THREE.LineBasicMaterial({ color: 0x3fb97c })
);
comGroup.add(comSphere, comFloorRing, comPlumbLine, supportPolyLine);

// 3. 14 Actuated Joint Rotation Axes
const jointAxesGroup = new THREE.Group();
scene.add(jointAxesGroup);
const jointAxisPool = [];
for (let i = 0; i < 14; i++) {
  const mat = new THREE.MeshBasicMaterial({ color: 0x58a6ff });
  const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.0028, 0.0028, 0.056, 8), mat);
  rod.visible = false;
  jointAxesGroup.add(rod);
  jointAxisPool.push({ rod, mat });
}

// 4. VL53L5CX 3D ToF Depth Ray Cone (64 rays + hit dots)
const tofGroup = new THREE.Group();
scene.add(tofGroup);
const tofRayPositions = new Float32Array(64 * 2 * 3);
const tofRayGeo = new THREE.BufferGeometry();
tofRayGeo.setAttribute("position", new THREE.BufferAttribute(tofRayPositions, 3));
const tofRayLines = new THREE.LineSegments(
  tofRayGeo,
  new THREE.LineBasicMaterial({ color: 0x58a6ff, transparent: true, opacity: 0.35 })
);
const tofDotPositions = new Float32Array(64 * 3);
const tofDotGeo = new THREE.BufferGeometry();
tofDotGeo.setAttribute("position", new THREE.BufferAttribute(tofDotPositions, 3));
const tofDots = new THREE.Points(
  tofDotGeo,
  new THREE.PointsMaterial({ color: 0xf3ad47, size: 0.016 })
);
tofGroup.add(tofRayLines, tofDots);
tofGroup.visible = false;

// 5. Trunk Trajectory Breadcrumb Trail
const MAX_TRAIL_PTS = 300;
const trailPoints = [];
const trailPositions = new Float32Array(MAX_TRAIL_PTS * 3);
const trailGeo = new THREE.BufferGeometry();
trailGeo.setAttribute("position", new THREE.BufferAttribute(trailPositions, 3));
trailGeo.setDrawRange(0, 0);
const trailLine = new THREE.Line(
  trailGeo,
  new THREE.LineBasicMaterial({ color: 0xe89b2d, transparent: true, opacity: 0.85 })
);
scene.add(trailLine);

function clearTrail() {
  trailPoints.length = 0;
  trailGeo.setDrawRange(0, 0);
}

function applyVisFlags() {
  contactOverlayGroup.visible = state.vis.contacts;
  comGroup.visible = state.vis.com;
  jointAxesGroup.visible = state.vis.axes;
  tofGroup.visible = state.vis.tof;
  trailLine.visible = state.vis.trail;
  for (const m of collisionMeshes) m.visible = state.vis.collisions;
  for (const mat of visualMaterials) {
    mat.transparent = state.vis.xray;
    mat.opacity = state.vis.xray ? 0.26 : 1.0;
    mat.depthWrite = !state.vis.xray;
    mat.wireframe = state.vis.wireframe;
    mat.needsUpdate = true;
  }
  $$("[data-vis]").forEach((b) => {
    const active = Boolean(state.vis[b.dataset.vis]);
    b.classList.toggle("active", active);
    b.setAttribute("aria-pressed", String(active));
  });
  $$("[data-vis-chk]").forEach((c) => {
    c.checked = Boolean(state.vis[c.dataset.visChk]);
  });
}

function updateMujocoOverlays(f) {
  const mv = f.mujoco_vis;
  if (!mv) return;

  // 1. Contact points + GRF arrows
  if (state.vis.contacts) {
    const cons = mv.contacts || [];
    for (let i = 0; i < contactPool.length; i++) {
      const slot = contactPool[i];
      if (i < cons.length) {
        const c = cons[i];
        const p = mjPosToThree(c.pos);
        const fv = mjVecToThree(c.force);
        const mag = fv.length();
        slot.disc.visible = true;
        slot.disc.position.set(p.x, Math.max(0.002, p.y), p.z);
        if (mag > 0.08) {
          slot.arrow.visible = true;
          slot.arrow.position.copy(p);
          slot.arrow.setDirection(fv.clone().normalize());
          const len = Math.min(0.32, Math.max(0.03, mag * 0.035));
          slot.arrow.setLength(len, Math.min(0.028, len * 0.3), 0.014);
          slot.arrow.setColor(mag > 8.0 ? 0xe5534b : mag > 4.0 ? 0xe89b2d : 0x3fb97c);
        } else {
          slot.arrow.visible = false;
        }
      } else {
        slot.disc.visible = false;
        slot.arrow.visible = false;
      }
    }
  }

  // 2. CoM sphere + plumb line + foot support polygon
  if (state.vis.com && mv.com) {
    const c3 = mjPosToThree(mv.com);
    comSphere.position.copy(c3);
    comFloorRing.position.set(c3.x, 0.0025, c3.z);
    const pa = comPlumbGeo.attributes.position.array;
    pa[0] = c3.x; pa[1] = 0.002; pa[2] = c3.z;
    pa[3] = c3.x; pa[4] = c3.y; pa[5] = c3.z;
    comPlumbGeo.attributes.position.needsUpdate = true;

    const fl = mv.foot_soles?.left;
    const fr = mv.foot_soles?.right;
    if (fl && fr) {
      const l3 = mjPosToThree(fl);
      const r3 = mjPosToThree(fr);
      const pad = 0.032;
      const sa = supportPolyGeo.attributes.position.array;
      const corners = [
        [l3.x - pad, 0.003, l3.z - pad],
        [r3.x + pad, 0.003, r3.z - pad],
        [r3.x + pad, 0.003, r3.z + pad],
        [l3.x - pad, 0.003, l3.z + pad],
        [l3.x - pad, 0.003, l3.z - pad],
      ];
      corners.forEach((pt, idx) => {
        sa[idx * 3] = pt[0]; sa[idx * 3 + 1] = pt[1]; sa[idx * 3 + 2] = pt[2];
      });
      supportPolyGeo.attributes.position.needsUpdate = true;
      const minX = Math.min(l3.x, r3.x) - pad;
      const maxX = Math.max(l3.x, r3.x) + pad;
      const minZ = Math.min(l3.z, r3.z) - pad;
      const maxZ = Math.max(l3.z, r3.z) + pad;
      const inside = c3.x >= minX && c3.x <= maxX && c3.z >= minZ && c3.z <= maxZ;
      comFloorRing.material.color.setHex(inside ? 0x3fb97c : 0xe5534b);
      supportPolyLine.material.color.setHex(inside ? 0x3fb97c : 0xe89b2d);
    }
  }

  // 3. 14 Actuated Joint Rotation Axes
  if (state.vis.axes && mv.joint_axes) {
    const up = new THREE.Vector3(0, 1, 0);
    for (let i = 0; i < jointAxisPool.length; i++) {
      const slot = jointAxisPool[i];
      const ja = mv.joint_axes[i];
      if (!ja) {
        slot.rod.visible = false;
        continue;
      }
      slot.rod.visible = true;
      slot.rod.position.copy(mjPosToThree(ja.anchor));
      const dir = mjVecToThree(ja.axis).normalize();
      slot.rod.quaternion.setFromUnitVectors(up, dir);
      slot.mat.color.setHex(ja.torque_ratio > 0.78 ? 0xe5534b : ja.torque_ratio > 0.45 ? 0xe89b2d : 0x58a6ff);
    }
  }

  // 4. 3D ToF Depth Ray Cone
  if (state.vis.tof && mv.tof_site && f.tof && f.tof.length === 8) {
    const origin = mjPosToThree(mv.tof_site.pos);
    const xm = mv.tof_site.xmat;
    const fovRad = (45 * Math.PI) / 180;
    let k = 0;
    for (let r = 0; r < 8; r++) {
      const vAng = ((r - 3.5) / 7) * fovRad;
      for (let c = 0; c < 8; c++) {
        const hAng = ((c - 3.5) / 7) * fovRad;
        // Local ray in MuJoCo site frame (+X forward, +Y left, +Z up)
        const lx = 1.0;
        const ly = -Math.tan(hAng);
        const lz = -Math.tan(vAng);
        const norm = Math.hypot(lx, ly, lz);
        const rx = lx / norm, ry = ly / norm, rz = lz / norm;
        const wx = xm[0] * rx + xm[1] * ry + xm[2] * rz;
        const wy = xm[3] * rx + xm[4] * ry + xm[5] * rz;
        const wz = xm[6] * rx + xm[7] * ry + xm[8] * rz;
        const d = Math.min(2.2, Number(f.tof[r][c]) || 1.0);
        const dir3 = mjVecToThree([wx, wy, wz]);
        const end = origin.clone().addScaledVector(dir3, d);

        tofRayPositions[k * 6 + 0] = origin.x;
        tofRayPositions[k * 6 + 1] = origin.y;
        tofRayPositions[k * 6 + 2] = origin.z;
        tofRayPositions[k * 6 + 3] = end.x;
        tofRayPositions[k * 6 + 4] = end.y;
        tofRayPositions[k * 6 + 5] = end.z;

        tofDotPositions[k * 3 + 0] = end.x;
        tofDotPositions[k * 3 + 1] = end.y;
        tofDotPositions[k * 3 + 2] = end.z;
        k++;
      }
    }
    tofRayGeo.attributes.position.needsUpdate = true;
    tofDotGeo.attributes.position.needsUpdate = true;
  }

  // 5. Trunk trajectory trail
  if (f.duck_pos_xy) {
    const p3 = new THREE.Vector3(f.duck_pos_xy[0], 0.004, -f.duck_pos_xy[1]);
    const last = trailPoints[trailPoints.length - 1];
    if (!last || last.distanceToSquared(p3) > 0.00025) {
      trailPoints.push(p3);
      if (trailPoints.length > MAX_TRAIL_PTS) trailPoints.shift();
      for (let i = 0; i < trailPoints.length; i++) {
        trailPositions[i * 3 + 0] = trailPoints[i].x;
        trailPositions[i * 3 + 1] = trailPoints[i].y;
        trailPositions[i * 3 + 2] = trailPoints[i].z;
      }
      trailGeo.setDrawRange(0, trailPoints.length);
      trailGeo.attributes.position.needsUpdate = true;
    }
  }
}

async function initRobotMeshes() {
  const [entries, collisions] = await Promise.all([
    apiJson("/api/scene/meshes"),
    apiJson("/api/scene/collisions"),
  ]);
  const loader = new STLLoader();
  const meshCache = new Map();

  const ensureBodyGroup = (bodyName) => {
    if (!bodyGroups.has(bodyName)) {
      const grp = new THREE.Group();
      scene.add(grp);
      bodyGroups.set(bodyName, grp);
    }
    return bodyGroups.get(bodyName);
  };

  for (const e of entries) {
    const grp = ensureBodyGroup(e.body);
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
    visualMaterials.push(mat);
    const m = new THREE.Mesh(geom, mat);
    m.castShadow = true;
    m.receiveShadow = true;
    m.position.set(e.pos[0], e.pos[1], e.pos[2]);
    m.quaternion.set(e.quat[1], e.quat[2], e.quat[3], e.quat[0]);
    grp.add(m);
  }

  // Build MuJoCo collision primitive hulls (hidden until user toggles Collisions)
  const colMat = new THREE.MeshBasicMaterial({
    color: 0x3fb97c,
    wireframe: true,
    transparent: true,
    opacity: 0.55,
  });
  for (const c of collisions) {
    const grp = ensureBodyGroup(c.body);
    let geom = null;
    const s = c.size || [0.01, 0.01, 0.01];
    if (c.type === "box") {
      geom = new THREE.BoxGeometry(s[0] * 2, s[1] * 2, s[2] * 2);
    } else if (c.type === "sphere") {
      geom = new THREE.SphereGeometry(s[0], 12, 12);
    } else if (c.type === "capsule") {
      geom = new THREE.CapsuleGeometry(s[0], s[1] * 2, 6, 12);
      geom.rotateX(Math.PI / 2); // MuJoCo capsule is Z-aligned
    } else if (c.type === "cylinder") {
      geom = new THREE.CylinderGeometry(s[0], s[0], s[1] * 2, 12);
      geom.rotateX(Math.PI / 2);
    } else if (c.type === "ellipsoid") {
      geom = new THREE.SphereGeometry(1, 12, 12);
      geom.scale(s[0], s[1], s[2]);
    } else if (c.type === "mesh" && c.mesh && meshCache.has(c.mesh)) {
      geom = await meshCache.get(c.mesh);
    }
    if (!geom) continue;
    const cm = new THREE.Mesh(geom, colMat);
    cm.position.set(c.pos[0], c.pos[1], c.pos[2]);
    cm.quaternion.set(c.quat[1], c.quat[2], c.quat[3], c.quat[0]);
    cm.visible = state.vis.collisions;
    grp.add(cm);
    collisionMeshes.push(cm);
  }
  applyVisFlags();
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
let rafId = null;
const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

function startAnimate3D() {
  if (rafId !== null || document.hidden || state.view !== "sim") return;
  rafId = requestAnimationFrame(animate3D);
}

function stopAnimate3D() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}

document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopAnimate3D();
  else startAnimate3D();
});

function animate3D() {
  rafId = null;
  if (document.hidden || state.view !== "sim") return;
  rafId = requestAnimationFrame(animate3D);
  if (waypointGroup.visible && !reducedMotionQuery.matches) {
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
  } else if (state.camMode === "top") {
    controls.target.lerp(duckCenterThree, 0.2);
    camera.position.lerp(duckCenterThree.clone().add(new THREE.Vector3(0.02, 0.95, 0.02)), 0.12);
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
  const cells = [];
  for (let i = 0; i < 64; i++) {
    const c = document.createElement("div");
    c.className = "tof-cell";
    c.textContent = "-";
    cells.push(c);
  }
  tofGrid.replaceChildren(...cells);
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

  // Update live 60 FPS MuJoCo physics overlays (GRF arrows, CoM, joint axes, ToF rays, trail)
  updateMujocoOverlays(f);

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
  if (f.mujoco_vis) {
    const grf = Number(f.mujoco_vis.total_grf_n || 0);
    $("#hud-grf-pill").textContent = `GRF ${grf.toFixed(1)} N`;
    $("#mj-grf-val").textContent = `${grf.toFixed(2)} N`;
    $("#mj-ncon-val").textContent = String(f.mujoco_vis.ncon || 0);
    if (f.mujoco_vis.com) {
      $("#mj-com-xy").textContent = `${f.mujoco_vis.com[0].toFixed(2)}, ${f.mujoco_vis.com[1].toFixed(2)}`;
      $("#mj-com-z").textContent = `${f.mujoco_vis.com[2].toFixed(3)} m`;
    }
  }
  if (f.duck_pos_xy) {
    $("#hud-pos-label").textContent = `xy (${f.duck_pos_xy[0].toFixed(2)}, ${f.duck_pos_xy[1].toFixed(2)}) · z ${f.trunk_z.toFixed(3)} m`;
  }

  // S0 gauges
  if (f.s0) {
    $("#s0-gate-val").textContent = f.s0.gate.toFixed(2);
    $("#s0-gate-bar").style.width = `${Math.round(f.s0.gate * 100)}%`;
    $("#s0-beak-val").textContent = f.s0.beak.toFixed(2);
    $("#s0-beak-bar").style.width = `${Math.round(f.s0.beak * 100)}%`;
    $$(".emo-btn").forEach((b) => {
      const active = b.dataset.emo === f.s0.emotion;
      b.classList.toggle("active", active);
      b.setAttribute("aria-pressed", String(active));
    });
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
      (e) => `<button type="button" class="emo-btn ${e.name === "neutral" ? "active" : ""}" data-emo="${e.name}" aria-pressed="${e.name === "neutral" ? "true" : "false"}">${e.name}</button>`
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
    btnAuto.setAttribute("aria-pressed", String(Boolean(v.autonomous_enabled)));
  }
}

function renderCompanionState(comp) {
  state.companion = comp;
  updateVitalsUI(comp.vitals, comp.active_trick, comp.target_xy);
  const llmCfg = comp.llm_config || {};
  $("#comp-kpi-director").textContent = comp.llm_enabled
    ? `LLMDirector (${llmCfg.model || "connected"})`
    : "RuleBasedDirector (offline)";
  if (llmCfg.base_url && document.activeElement !== $("#llm-base-url")) {
    $("#llm-base-url").value = llmCfg.base_url;
  }
  if (llmCfg.model && document.activeElement !== $("#llm-model")) {
    $("#llm-model").value = llmCfg.model;
  }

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

const supportsLazyMedia = Object.hasOwn(HTMLMediaElement.prototype, "loading");
let lazyVideoObserver = null;

function observeLazyPolicyVideos(container) {
  if (supportsLazyMedia || typeof IntersectionObserver === "undefined") return;
  if (!lazyVideoObserver) {
    lazyVideoObserver = new IntersectionObserver(
      (entries, observer) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          const media = entry.target;
          if (media.dataset.src) {
            media.src = media.dataset.src;
            delete media.dataset.src;
          }
          if (media.dataset.preload) {
            media.preload = media.dataset.preload;
            delete media.dataset.preload;
          }
          media.load();
          observer.unobserve(media);
        }
      },
      { rootMargin: "200px 0px" }
    );
  }
  for (const video of container.querySelectorAll('video[loading="lazy"]')) {
    if (video.getAttribute("src")) {
      video.dataset.src = video.getAttribute("src");
      video.removeAttribute("src");
    }
    video.dataset.preload = "metadata";
    video.preload = "none";
    lazyVideoObserver.observe(video);
  }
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
        ? `<video src="${escapeAttr(p.preview_mp4)}" width="640" height="360" loading="lazy" controls muted loop playsinline preload="none" aria-label="${escapeAttr(p.name)} simulation preview"></video>`
        : p.contact_sheet
        ? `<img src="${escapeAttr(p.contact_sheet)}" width="640" height="360" loading="lazy" alt="${escapeAttr(p.name)} contact sheet" />`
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
            <button type="button" class="btn btn-primary btn-xs" data-load-pol="${escapeAttr(p.onnx_path)}">Load in 3D Sim</button>
            ${p.contact_sheet ? `<button type="button" class="btn btn-xs" data-sheet="${escapeAttr(p.contact_sheet)}" data-sheet-name="${escapeAttr(p.name)}">Contact Sheet</button>` : ""}
            ${!p.is_s0 ? `<button type="button" class="btn btn-xs" data-eval-pol="${escapeAttr(p.onnx_path)}" data-eval-name="${escapeAttr(p.name)}">Run BAM Eval</button>` : ""}
            <button type="button" class="btn btn-xs" data-copy="${escapeAttr(p.deploy_cmd)}">Copy Deploy</button>
          </div>
        </div>
      </article>`;
    })
    .join("");
  observeLazyPolicyVideos(grid);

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
           <pre class="code-block" role="region" tabindex="0"><code>${escapeHtml(JSON.stringify(rep.safety_gates, null, 2))}</code></pre>
           <pre class="code-block" role="region" tabindex="0" style="margin-top:10px;"><code>${escapeHtml(JSON.stringify(rep.scenarios, null, 2))}</code></pre>`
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
      <tr class="${sel}" data-run="${escapeAttr(r.run_name)}" tabindex="0" aria-selected="${sel ? "true" : "false"}" style="cursor:pointer;">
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
  const dlg = $("#modal-dialog");
  $("#modal-title").textContent = title;
  $("#modal-content").innerHTML = html;
  if (reducedMotionQuery.matches) {
    for (const v of $("#modal-content").querySelectorAll("video[autoplay]")) {
      v.removeAttribute("autoplay");
      v.pause();
    }
  }
  if (!dlg.open) dlg.showModal();
}

function closeModal() {
  const dlg = $("#modal-dialog");
  if (dlg?.open) dlg.close();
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
      $$(".nav-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        if (active) b.setAttribute("aria-current", "page");
        else b.removeAttribute("aria-current");
      });
      $$(".view-panel").forEach((p) => p.classList.toggle("active", p.id === `view-${v}`));
      const heading = viewTitles[v] || "MargotDuck Hub";
      $("#topbar-title").textContent = heading;
      document.title = `${heading} | MargotDuck Hub`;
      if (v === "sim") {
        startAnimate3D();
        setTimeout(resizeViewport, 20);
      } else {
        stopAnimate3D();
      }
      if (v === "companion") refreshCompanion();
      if (v === "policies") loadPolicyCatalog();
      if (v === "training") loadRunsAndSkills();
      if (v === "hardware") loadHardware();
    });
  });

  // Dock ARIA tablist with Left/Right/Home/End keyboard navigation
  const dockTabs = $$(".dock-tab");
  const activateDockTab = (tab, moveFocus = false) => {
    dockTabs.forEach((t) => {
      const selected = t === tab;
      t.classList.toggle("active", selected);
      t.setAttribute("aria-selected", String(selected));
      t.tabIndex = selected ? 0 : -1;
    });
    $$(".dock-pane").forEach((p) => {
      const active = p.id === `dock-${tab.dataset.dock}`;
      p.classList.toggle("active", active);
      p.hidden = !active;
    });
    if (moveFocus) tab.focus();
  };
  dockTabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activateDockTab(tab));
    tab.addEventListener("keydown", (ev) => {
      let next = null;
      if (ev.key === "ArrowRight") next = (idx + 1) % dockTabs.length;
      else if (ev.key === "ArrowLeft") next = (idx - 1 + dockTabs.length) % dockTabs.length;
      else if (ev.key === "Home") next = 0;
      else if (ev.key === "End") next = dockTabs.length - 1;
      if (next !== null) {
        ev.preventDefault();
        activateDockTab(dockTabs[next], true);
      }
    });
  });

  // Camera buttons
  $$("[data-cam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.camMode = btn.dataset.cam;
      $$("[data-cam]").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-pressed", String(active));
      });
    });
  });

  // MuJoCo 60 FPS visualization overlay toggles (HUD pills + dock checkboxes stay in sync)
  $$("[data-vis]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const k = btn.dataset.vis;
      state.vis[k] = !state.vis[k];
      applyVisFlags();
    });
  });
  $$("[data-vis-chk]").forEach((chk) => {
    chk.addEventListener("change", () => {
      state.vis[chk.dataset.visChk] = chk.checked;
      applyVisFlags();
    });
  });
  $("#btn-clear-trail").addEventListener("click", () => {
    clearTrail();
    showToast("Cleared trajectory trail");
  });

  // Native MuJoCo MjvOption Inspector Modal
  const openMujocoSnapModal = () => {
    const flags = {
      contacts: state.vis.contacts,
      forces: state.vis.contacts,
      com: state.vis.com,
      joints: state.vis.axes,
      inertia: false,
      convexhull: false,
      collisions: state.vis.collisions,
      transparent: state.vis.xray,
      wireframe: state.vis.wireframe,
      azimuth: 135,
      elevation: -18,
      distance: 0.68,
    };
    openModal(
      "Native MuJoCo MjvOption Renderer",
      `<div style="display:grid;gap:12px;">
        <div style="background:#0d0f12;border:1px solid var(--border);border-radius:8px;overflow:hidden;min-height:360px;display:grid;place-items:center;">
          <img id="mj-snap-img" width="800" height="480" alt="Native MuJoCo render" style="width:100%;max-height:460px;object-fit:contain;display:block;" />
        </div>
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:6px;font-size:12px;">
          <label><input type="checkbox" data-mjs="contacts" ${flags.contacts ? "checked" : ""}/> Contact Points</label>
          <label><input type="checkbox" data-mjs="forces" ${flags.forces ? "checked" : ""}/> Contact Forces</label>
          <label><input type="checkbox" data-mjs="com" ${flags.com ? "checked" : ""}/> Center of Mass</label>
          <label><input type="checkbox" data-mjs="joints" ${flags.joints ? "checked" : ""}/> Joint Axes</label>
          <label><input type="checkbox" data-mjs="inertia" /> Inertia Ellipsoids</label>
          <label><input type="checkbox" data-mjs="convexhull" /> Convex Hulls</label>
          <label><input type="checkbox" data-mjs="collisions" ${flags.collisions ? "checked" : ""}/> Collision Geoms</label>
          <label><input type="checkbox" data-mjs="transparent" ${flags.transparent ? "checked" : ""}/> Transparent Skin</label>
          <label><input type="checkbox" data-mjs="wireframe" ${flags.wireframe ? "checked" : ""}/> Wireframe</label>
        </div>
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;font-size:12px;">
          <label for="mjs-az">Azimuth <input type="range" id="mjs-az" min="0" max="360" value="135" /></label>
          <label for="mjs-el">Elevation <input type="range" id="mjs-el" min="-75" max="15" value="-18" /></label>
          <label for="mjs-dist">Distance <input type="range" id="mjs-dist" min="0.35" max="1.6" step="0.05" value="0.68" /></label>
        </div>
        <div style="display:flex;gap:8px;align-items:center;">
          <button type="button" class="btn btn-primary btn-sm" id="mjs-refresh">Render Fresh Frame</button>
          <span id="mjs-status" style="font-family:var(--font-mono);font-size:11.5px;color:var(--text-muted);">Rendering via mujoco.Renderer...</span>
        </div>
      </div>`
    );

    const refreshSnap = () => {
      const qs = new URLSearchParams();
      $$("[data-mjs]").forEach((el) => qs.set(el.dataset.mjs, el.checked ? "true" : "false"));
      qs.set("azimuth", $("#mjs-az").value);
      qs.set("elevation", $("#mjs-el").value);
      qs.set("distance", $("#mjs-dist").value);
      qs.set("t", String(Date.now()));
      $("#mjs-status").textContent = "Rendering native MuJoCo frame...";
      const img = $("#mj-snap-img");
      img.onload = () => {
        $("#mjs-status").textContent = `Rendered from live sim (az=${$("#mjs-az").value}°, el=${$("#mjs-el").value}°, d=${$("#mjs-dist").value}m)`;
      };
      img.src = `/api/sim/mujoco_frame.jpg?${qs.toString()}`;
    };
    $("#mjs-refresh").addEventListener("click", refreshSnap);
    $$("[data-mjs]").forEach((el) => el.addEventListener("change", refreshSnap));
    ["#mjs-az", "#mjs-el", "#mjs-dist"].forEach((s) => $(s).addEventListener("change", refreshSnap));
    refreshSnap();
  };

  // On-demand MuJoCo MP4 + 3x3 Contact Sheet Renderer
  const triggerRenderMp4 = async () => {
    showToast("Rendering MuJoCo MP4 + contact sheet in background...");
    try {
      const job = await apiJson("/api/sim/render_clip", {
        method: "POST",
        body: JSON.stringify({
          duration_s: 4.0,
          spawn_mode: "standing",
          vx: parseFloat($("#sl-vx").value) || 0.0,
          vyaw: parseFloat($("#sl-vyaw").value) || 0.0,
        }),
      });
      const poll = setInterval(async () => {
        const st = await apiJson(`/api/sim/render_jobs/${job.job_id}`);
        if (st.status === "completed") {
          clearInterval(poll);
          openModal(
            "MuJoCo Rollout MP4 & 3×3 Contact Sheet",
            `<div style="display:grid;gap:12px;">
              <video src="${escapeAttr(st.video_url)}" width="800" height="480" controls autoplay loop muted playsinline style="width:100%;border-radius:8px;border:1px solid var(--border);"></video>
              <img src="${escapeAttr(st.sheet_url)}" width="900" height="540" alt="Rollout 3x3 contact sheet" style="width:100%;border-radius:8px;border:1px solid var(--border);" />
            </div>`
          );
        } else if (st.status === "failed") {
          clearInterval(poll);
          showToast(`Render failed: ${st.error}`);
        }
      }, 2000);
    } catch (e) {
      showToast(`Render error: ${e.message}`);
    }
  };

  $("#btn-mujoco-snap").addEventListener("click", openMujocoSnapModal);
  $("#btn-dock-mujoco-snap").addEventListener("click", openMujocoSnapModal);
  $("#btn-render-mp4").addEventListener("click", triggerRenderMp4);
  $("#btn-dock-render-mp4").addEventListener("click", triggerRenderMp4);

  // Waypoint click mode
  $("#btn-waypoint-mode").addEventListener("click", (ev) => {
    state.waypointMode = !state.waypointMode;
    ev.target.classList.toggle("active", state.waypointMode);
    ev.target.setAttribute("aria-pressed", String(state.waypointMode));
    ev.target.textContent = `Follow Click: ${state.waypointMode ? "On" : "Off"}`;
    if (state.waypointMode) showToast("Click anywhere on the 3D floor to send Margot there");
  });

  // WebM canvas recording
  $("#btn-record-canvas").addEventListener("click", (ev) => {
    if (state.recorder && state.recorder.state === "recording") {
      state.recorder.stop();
      ev.target.textContent = "Rec WebM";
      ev.target.classList.remove("active");
      ev.target.setAttribute("aria-pressed", "false");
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
      ev.target.textContent = "Stop Rec";
      ev.target.classList.add("active");
      ev.target.setAttribute("aria-pressed", "true");
      showToast("Recording 3D viewport...");
    } catch (e) {
      showToast(`Recording unavailable: ${e.message}`);
    }
  });

  // Topbar speed / pause / single-step / audio / reset
  $("#sel-sim-speed").addEventListener("change", async (ev) => {
    const speed = parseFloat(ev.target.value) || 1.0;
    await apiJson("/api/sim/speed", { method: "POST", body: JSON.stringify({ speed }) });
    showToast(`MuJoCo speed: ${speed}x`);
  });

  $("#btn-step-sim").addEventListener("click", async () => {
    state.paused = true;
    const pauseBtn = $("#btn-pause-sim");
    pauseBtn.textContent = "Resume";
    pauseBtn.setAttribute("aria-pressed", "true");
    await apiJson("/api/sim/step", { method: "POST" });
  });

  $("#btn-audio-toggle").addEventListener("click", (ev) => {
    state.audioEnabled = !state.audioEnabled;
    ev.target.textContent = `Quack: ${state.audioEnabled ? "On" : "Off"}`;
    ev.target.setAttribute("aria-pressed", String(state.audioEnabled));
    if (state.audioEnabled) playQuack("happy");
  });

  $("#btn-pause-sim").addEventListener("click", async (ev) => {
    state.paused = !state.paused;
    await apiJson("/api/sim/pause", { method: "POST", body: JSON.stringify({ paused: state.paused }) });
    ev.target.textContent = state.paused ? "Resume" : "Pause";
    ev.target.setAttribute("aria-pressed", String(state.paused));
  });

  $("#btn-quick-reset").addEventListener("click", async () => {
    clearTrail();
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

  // WASD teleop keyboard shortcuts (ignored while typing or when a modal dialog is open)
  window.addEventListener("keydown", (ev) => {
    if ($("#modal-dialog")?.open) return;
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

  const chatForm = $("#comp-chat-form");
  const chatInput = $("#comp-chat-input");
  chatInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      if (ev.isComposing || ev.keyCode === 229) return;
      chatForm.requestSubmit();
    }
  });
  chatForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    const msg = chatInput.value;
    chatInput.value = "";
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
        const active = b === btn;
        b.classList.toggle("btn-primary", active);
        b.setAttribute("aria-pressed", String(active));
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
        `<img src="${escapeAttr(sheetBtn.dataset.sheet)}" width="900" height="540" alt="${escapeAttr(sheetBtn.dataset.sheetName)} 3x3 contact sheet" style="width:100%;border-radius:8px;border:1px solid var(--border);" />`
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

  // Training view events (click + keyboard Enter/Space on run rows)
  $("#btn-reload-runs").addEventListener("click", loadRunsAndSkills);
  const runsTbody = $("#runs-table tbody");
  runsTbody.addEventListener("click", (ev) => {
    const tr = ev.target.closest("tr[data-run]");
    if (tr) selectRun(tr.dataset.run);
  });
  runsTbody.addEventListener("keydown", (ev) => {
    const tr = ev.target.closest("tr[data-run]");
    if (!tr) return;
    if (ev.key === "Enter") {
      selectRun(tr.dataset.run);
    } else if (ev.key === " ") {
      ev.preventDefault();
    }
  });
  runsTbody.addEventListener("keyup", (ev) => {
    const tr = ev.target.closest("tr[data-run]");
    if (tr && ev.key === " ") selectRun(tr.dataset.run);
  });
  $("#chart-metric-select").addEventListener("change", drawLearningCurve);
  ["#tr-skill", "#tr-target", "#tr-gpu", "#tr-iters"].forEach((s) => $(s).addEventListener("change", updateTrainCommand));
  $("#btn-copy-train-cmd").addEventListener("click", () => {
    navigator.clipboard?.writeText($("#tr-cmd-out").textContent);
    showToast("Copied training command");
  });

  // Companion OpenAI-compatible LLM Brain configuration
  $("#comp-llm-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    try {
      const base_url = $("#llm-base-url").value.trim();
      const model = $("#llm-model").value.trim();
      const api_key = $("#llm-api-key").value.trim();
      const comp = await apiJson("/api/companion/llm", {
        method: "POST",
        body: JSON.stringify({
          base_url,
          model,
          api_key: api_key || undefined,
          enabled: true,
        }),
      });
      $("#llm-api-key").value = "";
      renderCompanionState(comp);
      showToast(
        comp.llm_enabled
          ? `Connected LLM brain (${comp.llm_config?.model || model})`
          : "Provide an API key or localhost base URL to enable LLM"
      );
    } catch (e) {
      showToast(`LLM config error: ${e.message}`);
    }
  });
  $("#btn-llm-disconnect").addEventListener("click", async () => {
    const comp = await apiJson("/api/companion/llm", {
      method: "POST",
      body: JSON.stringify({ enabled: false }),
    });
    renderCompanionState(comp);
    showToast("Switched Companion Brain back to offline RuleBasedDirector");
  });

  // Fleet hardware rehearsal & Hugging Face publish command generator
  $("#btn-hw-rehearse").addEventListener("click", async () => {
    $("#hw-rehearse-out").textContent = "Running ONNX contract checks + robotd Unix-socket rehearsal...";
    try {
      const rep = await apiJson("/api/hardware/rehearse", {
        method: "POST",
        body: JSON.stringify({
          host: $("#hw-rehearse-host").value.trim() || "microduck.local",
          hf_user: $("#hw-hf-user").value.trim() || "<hf-user>",
        }),
      });
      const sr = rep.socket_rehearsal;
      const lines = [
        `Socket rehearsal (${sr.mode} @ ${sr.socket_path}): ${sr.passed ? "PASS" : "FAIL"} (${sr.checks.length} checks)`,
        `Hardware-ready bundles (${rep.passing_bundles.length}): ${rep.passing_bundles.join(", ") || "none"}`,
        `Flagged / sim-only (${rep.flagged_bundles.length}): ${rep.flagged_bundles.join(", ") || "none"}`,
        "",
        "=== Hugging Face Hub Publish Commands (PASS bundles) ===",
      ];
      for (const b of rep.bundles) {
        if (b.hf_publish_cmd) lines.push(b.hf_publish_cmd);
      }
      lines.push("", "=== Real MicroDuck Deploy Commands (PASS bundles) ===");
      for (const b of rep.bundles) {
        if (b.hardware_deploy_cmd) lines.push(`# ${b.name} (${b.contract}, ${b.p95_ms} ms p95)\n${b.hardware_deploy_cmd}`);
      }
      $("#hw-rehearse-out").textContent = lines.join("\n");
      showToast(`Rehearsal complete: ${rep.passing_bundles.length} passing bundles`);
    } catch (e) {
      $("#hw-rehearse-out").textContent = `Rehearsal failed:\n${e.message}`;
      showToast("Rehearsal failed");
    }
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

  // Native <dialog> light-dismiss backdrop fallback for browsers without closedby="any"
  $("#modal-dialog").addEventListener("click", (ev) => {
    if (ev.target === ev.currentTarget) closeModal();
  });
}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
async function boot() {
  wireUI();
  initSensorWidgets();
  resizeViewport();
  startAnimate3D();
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
