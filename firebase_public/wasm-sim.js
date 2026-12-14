// Client-side 50 Hz MuJoCo WebAssembly + ONNX Runtime Web + Three.js 3D simulator
// for MargotDuck's 61D -> 14D custom MicroDuck policies.
// Zero server and zero COOP/COEP headers required (single-threaded WASM + WebGL 2).

import * as THREE from "three";
import { OrbitControls } from "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/controls/OrbitControls.js";
import loadMujoco from "https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.17.0/mujoco.js";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.bundle.min.mjs";

const MUJOCO_CDN_BASE = "https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.17.0/";
const ORT_CDN_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

const CTRL_DT = 0.02; // 50 Hz policy rate (4 x 0.005 s MuJoCo substeps)
const SUBSTEPS = 4;
const OBS_DIM = 61;
const ACTION_DIM = 14;
const ACTION_SCALE = 1.0;

const JOINT_NAMES = [
  "left_hip_yaw",
  "left_hip_roll",
  "left_hip_pitch",
  "left_knee",
  "left_ankle",
  "neck_pitch",
  "head_pitch",
  "head_yaw",
  "head_roll",
  "right_hip_yaw",
  "right_hip_roll",
  "right_hip_pitch",
  "right_knee",
  "right_ankle",
];

// Canonical STAND2 pose from src/margot_duck/contract.py
const DEFAULT_POSE = new Float32Array([
  0.0, -0.0873, -0.4579, -0.0049, 0.453,
  0.3491, 0.3491, 0.0, 0.0,
  0.0, 0.0873, 0.4579, 0.0049, -0.453,
]);

// MuJoCo enum integers from mujoco.d.ts
const MJ_OBJ_JOINT = 3;
const MJ_OBJ_ACTUATOR = 19;
const MJ_GEOM_PLANE = 0;
const MJ_GEOM_SPHERE = 2;
const MJ_GEOM_CAPSULE = 3;
const MJ_GEOM_ELLIPSOID = 4;
const MJ_GEOM_CYLINDER = 5;
const MJ_GEOM_BOX = 6;
const MJ_GEOM_MESH = 7;

function quatRotateInverse(qw, qx, qy, qz, vx, vy, vz) {
  const t0 = (qy * vz - qz * vy) * 2.0;
  const t1 = (qz * vx - qx * vz) * 2.0;
  const t2 = (qx * vy - qy * vx) * 2.0;
  return [
    vx - qw * t0 + (qy * t2 - qz * t1),
    vy - qw * t1 + (qz * t0 - qx * t2),
    vz - qw * t2 + (qx * t1 - qy * t0),
  ];
}

function mkdirpFS(fs, path) {
  const parts = path.split("/").filter(Boolean);
  let cur = "";
  for (const part of parts) {
    cur += `/${part}`;
    try {
      fs.mkdir(cur);
    } catch {
      // Directory already exists in MemFS
    }
  }
}

export class MargotWasmSimulator {
  constructor(elements) {
    this.els = elements;
    this.mj = null;
    this.model = null;
    this.data = null;
    this.renderer = null;
    this.scene = null;
    this.camera = null;
    this.controls = null;
    this.geomMeshes = [];
    this.policies = [];
    this.sessionCache = new Map();
    this.activePolicy = null;
    this.activeSession = null;

    this.jointQposIds = new Int32Array(ACTION_DIM);
    this.jointDofIds = new Int32Array(ACTION_DIM);
    this.actuatorIds = new Int32Array(ACTION_DIM);
    this.ballQposAdr = -1;
    this.ballDofAdr = -1;

    this.obsBuf = new Float32Array(OBS_DIM);
    this.lastAction = new Float32Array(ACTION_DIM);
    this.twistCmd = new Float32Array(3);
    this.headCmd = new Float32Array(4);
    this.bodyCmd = new Float32Array(6);

    this.keyState = new Set();
    this.dpadTwist = [0, 0, 0];
    this.sitTarget = 0.0;
    this.sitCurrent = 0.0;
    this.policyStartSimT = 0.0;

    this.initialized = false;
    this.running = false;
    this.stepping = false;
    this.rafId = null;
    this.lastFrameMs = 0;
    this.accumulator = 0;
    this.lastInferMs = 0;
    this.lastPhysicsMs = 0;
    this.tempMat4 = new THREE.Matrix4();

    this.reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ?? false;
  }

  setStatus(text) {
    if (this.els.status) this.els.status.textContent = text;
  }

  async loadManifest() {
    const res = await fetch("./sim/policies/manifest.json");
    if (!res.ok) throw new Error(`Policy manifest HTTP ${res.status}`);
    const data = await res.json();
    this.policies = data.policies || [];
    return this.policies;
  }

  async init(initialPolicyName = null) {
    if (this.initialized) {
      if (initialPolicyName) await this.selectPolicy(initialPolicyName);
      this.start();
      return;
    }

    this.setStatus("Loading MuJoCo WASM & ONNX Runtime Web...");
    if (this.policies.length === 0) {
      await this.loadManifest();
    }

    // Configure single-threaded WASM ORT (zero COOP/COEP headers required)
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = ORT_CDN_BASE;

    const [mj, filesRes] = await Promise.all([
      loadMujoco({
        locateFile: (file) => `${MUJOCO_CDN_BASE}${file}`,
      }),
      fetch("./sim/simulation/files.json"),
    ]);
    if (!filesRes.ok) throw new Error(`Simulation files.json HTTP ${filesRes.status}`);
    const fileList = await filesRes.json();
    this.mj = mj;

    this.setStatus(`Mounting ${fileList.length} robot XML & STL files...`);
    mkdirpFS(mj.FS, "/working/assets");

    const batchSize = 8;
    for (let i = 0; i < fileList.length; i += batchSize) {
      const slice = fileList.slice(i, i + batchSize);
      const buffers = await Promise.all(
        slice.map(async (relPath) => {
          const r = await fetch(`./sim/simulation/${relPath}`);
          if (!r.ok) throw new Error(`Failed to fetch sim asset ${relPath} (${r.status})`);
          return new Uint8Array(await r.arrayBuffer());
        }),
      );
      for (let j = 0; j < slice.length; j++) {
        const target = `/working/${slice[j]}`;
        const parent = target.slice(0, target.lastIndexOf("/"));
        mkdirpFS(mj.FS, parent);
        mj.FS.writeFile(target, buffers[j]);
      }
    }

    this.setStatus("Compiling MicroDuck MJCF physics...");
    this.model = mj.MjModel.mj_loadXML("/working/scene_wasm.xml");
    this.data = new mj.MjData(this.model);

    this._resolveIndices();
    this._setupThreeScene();
    this._buildSceneGeoms();
    this.resetDuck({ withBall: false });

    this.initialized = true;
    this._bindKeyboard();

    const targetName =
      initialPolicyName ||
      this.policies.find((p) => p.name === "velstand-colab")?.name ||
      this.policies[0]?.name;
    if (targetName) {
      await this.selectPolicy(targetName);
    }

    if (this.reducedMotion) {
      this.running = false;
      this.setStatus("Ready (paused for reduced motion; click Resume)");
      this._syncTransforms();
      this.renderer.render(this.scene, this.camera);
    } else {
      this.start();
    }
  }

  _resolveIndices() {
    const { mj, model } = this;
    for (let i = 0; i < ACTION_DIM; i++) {
      const name = JOINT_NAMES[i];
      const jid = mj.mj_name2id(model, MJ_OBJ_JOINT, name);
      const aid = mj.mj_name2id(model, MJ_OBJ_ACTUATOR, name);
      if (jid < 0 || aid < 0) {
        throw new Error(`Missing joint/actuator ${name} in MJCF (jid=${jid}, aid=${aid})`);
      }
      this.jointQposIds[i] = model.jnt_qposadr[jid];
      this.jointDofIds[i] = model.jnt_dofadr[jid];
      this.actuatorIds[i] = aid;
    }

    const ballJid = mj.mj_name2id(model, MJ_OBJ_JOINT, "ball_free");
    if (ballJid >= 0) {
      this.ballQposAdr = model.jnt_qposadr[ballJid];
      this.ballDofAdr = model.jnt_dofadr[ballJid];
    }
  }

  _setupThreeScene() {
    const container = this.els.viewport;
    const width = Math.max(container.clientWidth || 720, 320);
    const height = Math.max(container.clientHeight || 420, 280);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
      preserveDrawingBuffer: true,
    });
    const gl = renderer.getContext();
    const glRenderer = String(gl?.getParameter?.(gl.RENDERER) || "");
    const isSoftwareGl = /swiftshader|llvmpipe|software/i.test(glRenderer);

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, isSoftwareGl ? 1 : 2));
    renderer.setSize(width, height);
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.domElement.setAttribute("role", "img");
    renderer.domElement.setAttribute("aria-label", "Interactive 3D MuJoCo WebAssembly MicroDuck simulation");

    container.replaceChildren(renderer.domElement);
    this.renderer = renderer;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x11151b);
    scene.fog = new THREE.Fog(0x11151b, 2.2, 6.5);
    this.scene = scene;

    // Keep Z-up so MuJoCo coordinates map 1:1 with zero axis swizzling
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.02, 20.0);
    camera.up.set(0, 0, 1);
    camera.position.set(0.42, -0.46, 0.28);
    this.camera = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0.0, 0.0, 0.11);
    controls.minDistance = 0.18;
    controls.maxDistance = 3.5;
    controls.maxPolarAngle = Math.PI * 0.49;
    controls.addEventListener("change", () => {
      if (!this.running && this.renderer && this.scene && this.camera) {
        this.renderer.render(this.scene, this.camera);
      }
    });
    controls.update();
    this.controls = controls;

    // Studio lighting
    const hemi = new THREE.HemisphereLight(0xf3f6fa, 0x20252e, 0.95);
    hemi.position.set(0, 0, 2);
    scene.add(hemi);
    this.hemiLight = hemi;

    const key = new THREE.DirectionalLight(0xfffaf2, 1.55);
    key.position.set(1.2, -1.0, 2.2);
    key.castShadow = !isSoftwareGl;
    key.shadow.mapSize.set(512, 512);
    key.shadow.camera.near = 0.2;
    key.shadow.camera.far = 6.0;
    const d = 1.4;
    key.shadow.camera.left = -d;
    key.shadow.camera.right = d;
    key.shadow.camera.top = d;
    key.shadow.camera.bottom = -d;
    key.shadow.bias = -0.0005;
    scene.add(key);

    const rim = new THREE.DirectionalLight(0xe6922e, 0.45);
    rim.position.set(-1.1, 1.2, 0.8);
    scene.add(rim);

    // Subtle ground grid on Z = 0.0005
    const grid = new THREE.GridHelper(6, 30, 0x333c48, 0x222831);
    grid.rotation.x = Math.PI / 2;
    grid.position.z = 0.0005;
    scene.add(grid);
    this.grid = grid;

    this.applyTheme(document.documentElement.dataset.theme || "dark");

    const ro = new ResizeObserver(() => {
      if (!this.renderer || !this.camera) return;
      const w = Math.max(container.clientWidth, 300);
      const h = Math.max(container.clientHeight, 260);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
    });
    ro.observe(container);
    this.resizeObserver = ro;
  }

  applyTheme(theme) {
    if (!this.scene) return;
    const isLight = theme === "light";
    const bgHex = isLight ? 0xe9e5dc : 0x11151b;
    this.scene.background = new THREE.Color(bgHex);
    this.scene.fog = new THREE.Fog(bgHex, 2.4, 7.0);
    if (this.hemiLight) {
      this.hemiLight.color.setHex(isLight ? 0xffffff : 0xf3f6fa);
      this.hemiLight.groundColor.setHex(isLight ? 0xd2ccc0 : 0x20252e);
      this.hemiLight.intensity = isLight ? 1.05 : 0.95;
    }
    if (this.grid) {
      this.scene.remove(this.grid);
      const grid = new THREE.GridHelper(
        6,
        30,
        isLight ? 0xb5aea2 : 0x333c48,
        isLight ? 0xd8d3c9 : 0x222831,
      );
      grid.rotation.x = Math.PI / 2;
      grid.position.z = 0.0005;
      this.scene.add(grid);
      this.grid = grid;
    }
    if (!this.running && this.renderer && this.camera) {
      this.renderer.render(this.scene, this.camera);
    }
  }

  _buildSceneGeoms() {
    const { model } = this;
    const ngeom = model.ngeom;
    const meshGeomCache = new Map();

    const getMeshBufferGeometry = (meshId) => {
      if (meshGeomCache.has(meshId)) return meshGeomCache.get(meshId);

      const vertAdr = model.mesh_vertadr[meshId];
      const vertNum = model.mesh_vertnum[meshId];
      const faceAdr = model.mesh_faceadr[meshId];
      const faceNum = model.mesh_facenum[meshId];

      const positions = new Float32Array(vertNum * 3);
      for (let v = 0; v < vertNum * 3; v++) {
        positions[v] = model.mesh_vert[vertAdr * 3 + v];
      }

      const indices = new Uint32Array(faceNum * 3);
      for (let f = 0; f < faceNum * 3; f++) {
        indices[f] = model.mesh_face[faceAdr * 3 + f];
      }

      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geom.setIndex(new THREE.BufferAttribute(indices, 1));
      geom.computeVertexNormals();
      meshGeomCache.set(meshId, geom);
      return geom;
    };

    this.geomMeshes = [];
    for (let g = 0; g < ngeom; g++) {
      const group = model.geom_group[g];
      const type = model.geom_type[g];
      // Skip collision-only proxy geoms (group >= 3)
      if (group >= 3) continue;

      let r = model.geom_rgba[g * 4 + 0];
      let gr = model.geom_rgba[g * 4 + 1];
      let b = model.geom_rgba[g * 4 + 2];
      let a = model.geom_rgba[g * 4 + 3];
      const matId = model.geom_matid[g];
      if (matId >= 0) {
        r = model.mat_rgba[matId * 4 + 0];
        gr = model.mat_rgba[matId * 4 + 1];
        b = model.mat_rgba[matId * 4 + 2];
        a = model.mat_rgba[matId * 4 + 3];
      }
      if (a <= 0.01) continue;

      let geometry = null;
      let isFloor = false;
      const sx = model.geom_size[g * 3 + 0];
      const sy = model.geom_size[g * 3 + 1];
      const sz = model.geom_size[g * 3 + 2];

      if (type === MJ_GEOM_PLANE) {
        geometry = new THREE.PlaneGeometry(12, 12);
        isFloor = true;
      } else if (type === MJ_GEOM_MESH) {
        const meshId = model.geom_dataid[g];
        if (meshId >= 0) geometry = getMeshBufferGeometry(meshId);
      } else if (type === MJ_GEOM_SPHERE) {
        geometry = new THREE.SphereGeometry(sx, 24, 18);
      } else if (type === MJ_GEOM_BOX) {
        geometry = new THREE.BoxGeometry(sx * 2, sy * 2, sz * 2);
      } else if (type === MJ_GEOM_CAPSULE) {
        geometry = new THREE.CapsuleGeometry(sx, sy * 2, 10, 16);
        geometry.rotateX(Math.PI / 2);
      } else if (type === MJ_GEOM_CYLINDER) {
        geometry = new THREE.CylinderGeometry(sx, sx, sy * 2, 20);
        geometry.rotateX(Math.PI / 2);
      } else if (type === MJ_GEOM_ELLIPSOID) {
        geometry = new THREE.SphereGeometry(1, 18, 14);
        geometry.scale(sx, sy, sz);
      }

      if (!geometry) continue;

      const material = isFloor
        ? new THREE.MeshStandardMaterial({ color: 0x111a26, roughness: 0.92, metalness: 0.05 })
        : new THREE.MeshStandardMaterial({
            color: new THREE.Color(r, gr, b),
            roughness: 0.42,
            metalness: 0.12,
            transparent: a < 0.99,
            opacity: a,
          });

      const mesh = new THREE.Mesh(geometry, material);
      mesh.castShadow = !isFloor;
      mesh.receiveShadow = true;
      this.scene.add(mesh);
      this.geomMeshes.push({ geomId: g, mesh, isFloor });
    }
  }

  _syncTransforms() {
    const { data, tempMat4 } = this;
    const xpos = data.geom_xpos;
    const xmat = data.geom_xmat;
    for (const entry of this.geomMeshes) {
      const i = entry.geomId;
      entry.mesh.position.set(xpos[i * 3 + 0], xpos[i * 3 + 1], xpos[i * 3 + 2]);
      const o = i * 9;
      tempMat4.set(
        xmat[o + 0], xmat[o + 1], xmat[o + 2], 0,
        xmat[o + 3], xmat[o + 4], xmat[o + 5], 0,
        xmat[o + 6], xmat[o + 7], xmat[o + 8], 0,
        0, 0, 0, 1,
      );
      entry.mesh.quaternion.setFromRotationMatrix(tempMat4);
    }

    // Gently track the duck's XY position so it never walks off-camera
    const tx = data.qpos[0];
    const ty = data.qpos[1];
    const tz = Math.max(0.06, Math.min(0.24, data.qpos[2]));
    const dx = tx - this.controls.target.x;
    const dy = ty - this.controls.target.y;
    this.controls.target.x += dx * 0.12;
    this.controls.target.y += dy * 0.12;
    this.controls.target.z += (tz - this.controls.target.z) * 0.08;
    this.camera.position.x += dx * 0.12;
    this.camera.position.y += dy * 0.12;
  }

  resetDuck({ withBall = false, ballSide = 0 } = {}) {
    if (!this.mj || !this.model || !this.data) return;
    this.mj.mj_resetData(this.model, this.data);

    // Trunk freejoint at STAND2 height
    this.data.qpos[0] = 0.0;
    this.data.qpos[1] = 0.0;
    this.data.qpos[2] = 0.12;
    this.data.qpos[3] = 1.0;
    this.data.qpos[4] = 0.0;
    this.data.qpos[5] = 0.0;
    this.data.qpos[6] = 0.0;

    for (let i = 0; i < ACTION_DIM; i++) {
      this.data.qpos[this.jointQposIds[i]] = DEFAULT_POSE[i];
      this.data.ctrl[this.actuatorIds[i]] = DEFAULT_POSE[i];
      this.lastAction[i] = 0.0;
    }

    this.placeBall({ nearDuck: withBall, side: ballSide });
    this.mj.mj_forward(this.model, this.data);
    this.policyStartSimT = this.data.time;
    this.sitTarget = 0.0;
    this.sitCurrent = 0.0;

    if (this.controls) {
      this.controls.target.set(0.0, 0.0, 0.11);
      this.camera.position.set(0.42, -0.46, 0.28);
      this.controls.update();
    }
    this._syncTransforms();
  }

  placeBall({ nearDuck = true, side = 0 } = {}) {
    if (this.ballQposAdr < 0 || !this.data) return;
    const tx = this.data.qpos[0];
    const ty = this.data.qpos[1];
    if (nearDuck) {
      // Position the 70mm orange ball just ahead of the duck's kicking foot
      this.data.qpos[this.ballQposAdr + 0] = tx + 0.145;
      this.data.qpos[this.ballQposAdr + 1] = ty + side;
      this.data.qpos[this.ballQposAdr + 2] = 0.036;
    } else {
      // Park the ball off to the side so non-kick skills stay uncluttered
      this.data.qpos[this.ballQposAdr + 0] = tx + 0.55;
      this.data.qpos[this.ballQposAdr + 1] = ty + 0.45;
      this.data.qpos[this.ballQposAdr + 2] = 0.036;
    }
    this.data.qpos[this.ballQposAdr + 3] = 1.0;
    this.data.qpos[this.ballQposAdr + 4] = 0.0;
    this.data.qpos[this.ballQposAdr + 5] = 0.0;
    this.data.qpos[this.ballQposAdr + 6] = 0.0;
    if (this.ballDofAdr >= 0) {
      for (let k = 0; k < 6; k++) this.data.qvel[this.ballDofAdr + k] = 0.0;
    }
    if (this.mj && this.model) this.mj.mj_forward(this.model, this.data);
  }

  async selectPolicy(name) {
    const spec = this.policies.find((p) => p.name === name);
    if (!spec) throw new Error(`Unknown WASM policy ${name}`);

    this._selectNonce = (this._selectNonce || 0) + 1;
    const nonce = this._selectNonce;

    this.setStatus(`Loading ${spec.name} ONNX...`);
    let session = this.sessionCache.get(spec.name);
    if (!session) {
      session = await ort.InferenceSession.create(spec.url, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      this.sessionCache.set(spec.name, session);
    }
    if (nonce !== this._selectNonce) return;

    this.activePolicy = spec;
    this.activeSession = session;
    this.policyStartSimT = this.data ? this.data.time : 0.0;
    this.sitTarget = spec.name === "sit-stand-colab" ? 1.0 : 0.0;
    this.sitCurrent = 0.0;

    if (spec.name === "kick-right-colab") {
      this.resetDuck({ withBall: true, ballSide: -0.045 });
    } else if (spec.name === "kick-left-colab") {
      this.resetDuck({ withBall: true, ballSide: 0.045 });
    } else if (spec.kind === "episodic") {
      this.resetDuck({ withBall: false });
    }

    if (this.els.policySelect && this.els.policySelect.value !== spec.name) {
      this.els.policySelect.value = spec.name;
    }
    if (this.els.sitBtn) {
      this.els.sitBtn.hidden = spec.command?.encoding !== "posture_flag";
      this.els.sitBtn.textContent = this.sitTarget > 0.5 ? "Command: Stand Up" : "Command: Sit Down";
    }
    this.setStatus(`Running ${spec.name} (${spec.kind}) at 50 Hz`);
  }

  toggleSitStand() {
    this.sitTarget = this.sitTarget > 0.5 ? 0.0 : 1.0;
    if (this.els.sitBtn) {
      this.els.sitBtn.textContent = this.sitTarget > 0.5 ? "Command: Stand Up" : "Command: Sit Down";
    }
  }

  setDpadTwist(vx, vy, vyaw) {
    this.dpadTwist = [vx, vy, vyaw];
  }

  _updateCommands() {
    const spec = this.activePolicy;
    const elapsed = Math.max(0, (this.data?.time || 0) - this.policyStartSimT);
    this.twistCmd.fill(0);
    this.headCmd.fill(0);
    this.bodyCmd.fill(0);

    if (!spec) return;
    const enc = spec.command?.encoding;

    if (enc === "posture_flag") {
      // Smooth slew between 0.0 (stand) and 1.0 (sit)
      const rate = CTRL_DT / Math.max(spec.ramp_s || 2.0, 0.25);
      if (this.sitCurrent < this.sitTarget) {
        this.sitCurrent = Math.min(this.sitTarget, this.sitCurrent + rate);
      } else if (this.sitCurrent > this.sitTarget) {
        this.sitCurrent = Math.max(this.sitTarget, this.sitCurrent - rate);
      }
      this.twistCmd[0] = this.sitCurrent;
      return;
    }

    if (enc === "phase") {
      const period = Number(spec.command.period_s || 4.0);
      const endPhase = Number(spec.command.end_phase || 0.7);
      const cycle = Math.max(endPhase * period + 0.8, 2.0);
      const localT = elapsed % cycle;
      const phi = Math.min(endPhase, localT / period);
      this.twistCmd[0] = Math.cos(2 * Math.PI * phi);
      this.twistCmd[1] = Math.sin(2 * Math.PI * phi);
      return;
    }

    if (spec.kind === "perpetual") {
      let vx = this.dpadTwist[0];
      let vy = this.dpadTwist[1];
      let vyaw = this.dpadTwist[2];

      const maxVx = spec.name === "sprint-colab" ? 0.55 : spec.name === "sneak-colab" ? 0.25 : 0.35;
      if (this.keyState.has("KeyW") || this.keyState.has("ArrowUp")) vx = maxVx;
      if (this.keyState.has("KeyS") || this.keyState.has("ArrowDown")) vx = -0.25;
      if (this.keyState.has("KeyQ")) vy = 0.2;
      if (this.keyState.has("KeyE")) vy = -0.2;
      if (this.keyState.has("KeyA") || this.keyState.has("ArrowLeft")) vyaw = 0.8;
      if (this.keyState.has("KeyD") || this.keyState.has("ArrowRight")) vyaw = -0.8;

      // Default gentle forward walk on perpetual policies if user isn't pressing keys
      if (vx === 0 && vy === 0 && vyaw === 0) {
        vx = spec.name === "sprint-colab" ? 0.48 : spec.name === "sneak-colab" ? 0.2 : 0.28;
      }
      this.twistCmd[0] = vx;
      this.twistCmd[1] = vy;
      this.twistCmd[2] = vyaw;
    }
  }

  _buildObservation() {
    const { data, obsBuf } = this;
    const qw = data.qpos[3];
    const qx = data.qpos[4];
    const qy = data.qpos[5];
    const qz = data.qpos[6];

    // [0:3] base_ang_vel (MuJoCo freejoint qvel[3:6] is already in local body frame)
    obsBuf[0] = data.qvel[3];
    obsBuf[1] = data.qvel[4];
    obsBuf[2] = data.qvel[5];

    // [3:6] projected_gravity (world [0, 0, -1] rotated into body frame)
    const pg = quatRotateInverse(qw, qx, qy, qz, 0.0, 0.0, -1.0);
    obsBuf[3] = pg[0];
    obsBuf[4] = pg[1];
    obsBuf[5] = pg[2];

    // [6:20] joint_pos_rel, [20:34] joint_vel, [34:48] last_action
    for (let i = 0; i < ACTION_DIM; i++) {
      obsBuf[6 + i] = data.qpos[this.jointQposIds[i]] - DEFAULT_POSE[i];
      obsBuf[20 + i] = data.qvel[this.jointDofIds[i]];
      obsBuf[34 + i] = this.lastAction[i];
    }

    // [48:51] twist_cmd, [51:55] head_pose_cmd, [55:61] body_pose_cmd
    obsBuf[48] = this.twistCmd[0];
    obsBuf[49] = this.twistCmd[1];
    obsBuf[50] = this.twistCmd[2];
    for (let i = 0; i < 4; i++) obsBuf[51 + i] = this.headCmd[i];
    for (let i = 0; i < 6; i++) obsBuf[55 + i] = this.bodyCmd[i];

    return obsBuf;
  }

  async _stepControlTick() {
    if (!this.activeSession || !this.mj || !this.model || !this.data) return;

    this._updateCommands();
    const obs = this._buildObservation();

    const t0 = performance.now();
    const inputName = this.activeSession.inputNames[0];
    const outputName = this.activeSession.outputNames[0];
    const tensor = new ort.Tensor("float32", obs, [1, OBS_DIM]);
    const results = await this.activeSession.run({ [inputName]: tensor });
    const action = results[outputName].data;
    this.lastInferMs = performance.now() - t0;

    for (let i = 0; i < ACTION_DIM; i++) {
      const a = Number.isFinite(action[i]) ? action[i] : 0.0;
      this.lastAction[i] = a;
      this.data.ctrl[this.actuatorIds[i]] = DEFAULT_POSE[i] + a * ACTION_SCALE;
    }

    const tp0 = performance.now();
    for (let s = 0; s < SUBSTEPS; s++) {
      this.mj.mj_step(this.model, this.data);
    }
    this.lastPhysicsMs = performance.now() - tp0;
  }

  _updateTelemetry() {
    if (!this.data) return;
    const qw = this.data.qpos[3];
    const qx = this.data.qpos[4];
    const qy = this.data.qpos[5];
    const qz = this.data.qpos[6];
    const pg = quatRotateInverse(qw, qx, qy, qz, 0, 0, -1);
    const cosTilt = Math.max(-1, Math.min(1, -pg[2]));
    const tiltDeg = (Math.acos(cosTilt) * 180) / Math.PI;

    if (this.els.statTime) this.els.statTime.textContent = `${this.data.time.toFixed(2)} s`;
    if (this.els.statZ) this.els.statZ.textContent = `${(this.data.qpos[2] * 100).toFixed(1)} cm`;
    if (this.els.statTilt) this.els.statTilt.textContent = `${tiltDeg.toFixed(1)}°`;
    if (this.els.statPerf) {
      this.els.statPerf.textContent = `${this.lastInferMs.toFixed(2)} ms ONNX / ${this.lastPhysicsMs.toFixed(2)} ms MuJoCo`;
    }
  }

  start() {
    if (!this.initialized) return;
    this.running = true;
    if (this.els.pauseBtn) this.els.pauseBtn.textContent = "Pause";
    this.lastFrameMs = performance.now();
    if (!this.rafId) {
      this.rafId = requestAnimationFrame((ts) => this._loop(ts));
    }
  }

  pause() {
    this.running = false;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.els.pauseBtn) this.els.pauseBtn.textContent = "Resume";
  }

  togglePause() {
    if (this.running) this.pause();
    else this.start();
  }

  async _loop(nowMs) {
    if (!this.running) {
      this.rafId = null;
      return;
    }
    this.rafId = requestAnimationFrame((ts) => this._loop(ts));
    const dt = Math.min(0.06, Math.max(0, (nowMs - this.lastFrameMs) / 1000));
    this.lastFrameMs = nowMs;

    if (this.running && !this.stepping) {
      this.accumulator += dt;
      if (this.accumulator >= CTRL_DT) {
        this.stepping = true;
        try {
          // Run up to 2 control ticks per animation frame to stay real-time at 50 Hz
          let ticks = 0;
          while (this.accumulator >= CTRL_DT && ticks < 2) {
            await this._stepControlTick();
            this.accumulator -= CTRL_DT;
            ticks += 1;
          }
          if (this.accumulator > CTRL_DT * 3) this.accumulator = 0;
          this._syncTransforms();
          this._updateTelemetry();
        } catch (err) {
          this.pause();
          this.setStatus(`Sim error: ${err?.message || err}`);
        } finally {
          this.stepping = false;
        }
      }
    }

    if (this.controls) this.controls.update();
    if (this.renderer && this.scene && this.camera) {
      this.renderer.render(this.scene, this.camera);
    }
  }

  _bindKeyboard() {
    const relevant = new Set(["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]);
    window.addEventListener("keydown", (ev) => {
      if (this.els.panel?.hidden) return;
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
      if (relevant.has(ev.code)) {
        this.keyState.add(ev.code);
        ev.preventDefault();
      }
    });
    window.addEventListener("keyup", (ev) => {
      this.keyState.delete(ev.code);
    });
  }
}
