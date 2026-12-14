// Three.js 3D MicroDuck STL stage with 60 FPS MuJoCo physics overlays,
// camera presets, click-to-follow floor raycast, WebM capture, and theme sync.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { apiJson } from "./api.js";

const Z_TO_Y = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2);

function mjPosToThree(p) {
  return new THREE.Vector3(p[0], p[2], -p[1]);
}

function mjVecToThree(v) {
  return new THREE.Vector3(v[0], v[2], -v[1]);
}

function mjQuatToThree(q) {
  const qMj = new THREE.Quaternion(q[1], q[2], q[3], q[0]);
  return Z_TO_Y.clone().multiply(qMj);
}

export class MicroDuckStage {
  constructor(canvas, wrapEl, { onWaypoint, onRecordChange }) {
    this.canvas = canvas;
    this.wrap = wrapEl;
    this.onWaypoint = onWaypoint;
    this.onRecordChange = onRecordChange;

    this.camMode = "orbit";
    this.waypointMode = false;
    this.active = true;
    this.rafId = null;
    this.reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ?? false;

    this.vis = {
      contacts: true,
      com: true,
      axes: false,
      collisions: false,
      xray: false,
      wireframe: false,
      tof: false,
      trail: true,
    };

    this.bodyGroups = new Map();
    this.visualMaterials = [];
    this.collisionMeshes = [];
    this.duckCenter = new THREE.Vector3(0, 0.13, 0);
    this.recorder = null;
    this.recordedChunks = [];

    this._initRenderer();
    this._initEnvironment();
    this._initOverlays();
    this._bindEvents();
  }

  _initRenderer() {
    const renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      preserveDrawingBuffer: true,
    });
    const gl = renderer.getContext();
    const dbg = gl?.getExtension?.("WEBGL_debug_renderer_info");
    const glName = String(
      (dbg ? gl?.getParameter?.(dbg.UNMASKED_RENDERER_WEBGL) : "") ||
        gl?.getParameter?.(gl.RENDERER) ||
        "",
    );
    this.isSoftwareGl = /swiftshader|llvmpipe|software|angle.*swiftshader/i.test(glName);

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, this.isSoftwareGl ? 1 : 2));
    renderer.shadowMap.enabled = !this.isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.06;
    this.renderer = renderer;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, 16 / 9, 0.01, 40);
    this.camera.position.set(0.54, 0.34, 0.44);

    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 0.22;
    this.controls.maxDistance = 4.2;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.target.set(0, 0.13, 0);
  }

  _initEnvironment() {
    this.hemi = new THREE.HemisphereLight(0xf6f8fc, 0x262b33, 1.15);
    this.scene.add(this.hemi);

    this.keyLight = new THREE.DirectionalLight(0xfff5e4, 1.5);
    this.keyLight.position.set(1.8, 3.2, 1.6);
    this.keyLight.castShadow = !this.isSoftwareGl;
    this.keyLight.shadow.mapSize.set(1024, 1024);
    this.keyLight.shadow.camera.near = 0.2;
    this.keyLight.shadow.camera.far = 8;
    const d = 1.6;
    this.keyLight.shadow.camera.left = -d;
    this.keyLight.shadow.camera.right = d;
    this.keyLight.shadow.camera.top = d;
    this.keyLight.shadow.camera.bottom = -d;
    this.keyLight.shadow.bias = -0.0005;
    this.scene.add(this.keyLight);

    this.rimLight = new THREE.DirectionalLight(0x9ec5ff, 0.5);
    this.rimLight.position.set(-2.0, 1.4, -1.6);
    this.scene.add(this.rimLight);

    this.floorMat = new THREE.MeshStandardMaterial({
      color: 0x15141a,
      roughness: 0.92,
      metalness: 0.03,
    });
    this.floorMesh = new THREE.Mesh(new THREE.PlaneGeometry(18, 18), this.floorMat);
    this.floorMesh.rotation.x = -Math.PI / 2;
    this.floorMesh.receiveShadow = true;
    this.scene.add(this.floorMesh);

    this.floorGrid = null;
    this.ringMaterials = [];
    for (const radius of [0.5, 1.0, 2.0]) {
      const mat = new THREE.MeshBasicMaterial({
        color: 0x2d2c32,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.6,
      });
      this.ringMaterials.push(mat);
      const ring = new THREE.Mesh(new THREE.RingGeometry(radius - 0.003, radius + 0.003, 72), mat);
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = 0.0014;
      this.scene.add(ring);
    }

    // Companion waypoint beacon
    this.waypointGroup = new THREE.Group();
    this.wpRing = new THREE.Mesh(
      new THREE.RingGeometry(0.052, 0.072, 32),
      new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide }),
    );
    this.wpRing.rotation.x = -Math.PI / 2;
    this.wpRing.position.y = 0.003;
    const wpDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.015, 16, 16),
      new THREE.MeshStandardMaterial({ color: 0xf59e0b, emissive: 0xd97706, emissiveIntensity: 0.5 }),
    );
    wpDot.position.y = 0.028;
    this.waypointGroup.add(this.wpRing, wpDot);
    this.waypointGroup.visible = false;
    this.scene.add(this.waypointGroup);

    this.applyTheme("dark");
  }

  applyTheme(theme) {
    const isLight = theme === "light";
    const bgHex = isLight ? 0xedece8 : 0x111015;
    const floorHex = isLight ? 0xe5e4df : 0x15141a;
    const ringHex = isLight ? 0xc5c2ba : 0x2d2c32;
    this.scene.background = new THREE.Color(bgHex);
    this.scene.fog = new THREE.Fog(bgHex, 4.2, 10.5);
    this.floorMat.color.setHex(floorHex);
    for (const rm of this.ringMaterials) rm.color.setHex(ringHex);
    if (this.floorGrid) this.scene.remove(this.floorGrid);
    const grid = new THREE.GridHelper(
      8,
      32,
      isLight ? 0xd2cfc7 : 0x26252c,
      isLight ? 0xdedcd5 : 0x1b1a20,
    );
    grid.position.y = 0.0008;
    this.scene.add(grid);
    this.floorGrid = grid;
    this.hemi.intensity = isLight ? 1.35 : 1.15;
  }

  _initOverlays() {
    // 1. Contact points + GRF force arrows
    this.contactGroup = new THREE.Group();
    this.scene.add(this.contactGroup);
    this.contactPool = [];
    for (let i = 0; i < 24; i++) {
      const disc = new THREE.Mesh(
        new THREE.CylinderGeometry(0.01, 0.01, 0.003, 14),
        new THREE.MeshBasicMaterial({ color: 0x34c77b }),
      );
      const arrow = new THREE.ArrowHelper(
        new THREE.Vector3(0, 1, 0),
        new THREE.Vector3(0, 0, 0),
        0.1,
        0xe6922e,
        0.022,
        0.014,
      );
      disc.visible = false;
      arrow.visible = false;
      this.contactGroup.add(disc, arrow);
      this.contactPool.push({ disc, arrow });
    }

    // 2. CoM sphere + plumb line + foot support polygon
    this.comGroup = new THREE.Group();
    this.scene.add(this.comGroup);
    this.comSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.017, 18, 18),
      new THREE.MeshStandardMaterial({ color: 0xe6922e, emissive: 0xe6922e, emissiveIntensity: 0.4, roughness: 0.3 }),
    );
    this.comFloorRing = new THREE.Mesh(
      new THREE.RingGeometry(0.012, 0.02, 24),
      new THREE.MeshBasicMaterial({ color: 0x34c77b, side: THREE.DoubleSide }),
    );
    this.comFloorRing.rotation.x = -Math.PI / 2;
    this.comFloorRing.position.y = 0.002;
    this.comPlumbGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(),
      new THREE.Vector3(0, 0.14, 0),
    ]);
    this.comPlumbLine = new THREE.Line(
      this.comPlumbGeo,
      new THREE.LineBasicMaterial({ color: 0xe6922e, transparent: true, opacity: 0.85 }),
    );
    this.supportPolyGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(),
      new THREE.Vector3(),
      new THREE.Vector3(),
      new THREE.Vector3(),
      new THREE.Vector3(),
    ]);
    this.supportPolyLine = new THREE.Line(
      this.supportPolyGeo,
      new THREE.LineBasicMaterial({ color: 0x34c77b }),
    );
    this.comGroup.add(this.comSphere, this.comFloorRing, this.comPlumbLine, this.supportPolyLine);

    // 3. 14 joint rotation axes
    this.jointAxesGroup = new THREE.Group();
    this.scene.add(this.jointAxesGroup);
    this.jointAxisPool = [];
    for (let i = 0; i < 14; i++) {
      const mat = new THREE.MeshBasicMaterial({ color: 0x5aa9fa });
      const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.0028, 0.0028, 0.056, 8), mat);
      rod.visible = false;
      this.jointAxesGroup.add(rod);
      this.jointAxisPool.push({ rod, mat });
    }

    // 4. 3D ToF depth ray cone (64 rays)
    this.tofGroup = new THREE.Group();
    this.scene.add(this.tofGroup);
    this.tofRayPositions = new Float32Array(64 * 2 * 3);
    this.tofRayGeo = new THREE.BufferGeometry();
    this.tofRayGeo.setAttribute("position", new THREE.BufferAttribute(this.tofRayPositions, 3));
    const tofRayLines = new THREE.LineSegments(
      this.tofRayGeo,
      new THREE.LineBasicMaterial({ color: 0x5aa9fa, transparent: true, opacity: 0.35 }),
    );
    this.tofDotPositions = new Float32Array(64 * 3);
    this.tofDotGeo = new THREE.BufferGeometry();
    this.tofDotGeo.setAttribute("position", new THREE.BufferAttribute(this.tofDotPositions, 3));
    const tofDots = new THREE.Points(
      this.tofDotGeo,
      new THREE.PointsMaterial({ color: 0xf2a444, size: 0.015 }),
    );
    this.tofGroup.add(tofRayLines, tofDots);
    this.tofGroup.visible = false;

    // 5. Trunk trajectory trail
    this.maxTrailPts = 300;
    this.trailPoints = [];
    this.trailPositions = new Float32Array(this.maxTrailPts * 3);
    this.trailGeo = new THREE.BufferGeometry();
    this.trailGeo.setAttribute("position", new THREE.BufferAttribute(this.trailPositions, 3));
    this.trailGeo.setDrawRange(0, 0);
    this.trailLine = new THREE.Line(
      this.trailGeo,
      new THREE.LineBasicMaterial({ color: 0xe6922e, transparent: true, opacity: 0.85 }),
    );
    this.scene.add(this.trailLine);
  }

  _bindEvents() {
    const ro = new ResizeObserver(() => this.resize());
    if (this.wrap) ro.observe(this.wrap);
    this.resizeObserver = ro;

    const raycaster = new THREE.Raycaster();
    const mouseNdc = new THREE.Vector2();
    this.canvas.addEventListener("click", (ev) => {
      if (!this.waypointMode) return;
      const rect = this.canvas.getBoundingClientRect();
      mouseNdc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      mouseNdc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(mouseNdc, this.camera);
      const hits = raycaster.intersectObject(this.floorMesh);
      if (hits.length > 0) {
        const pt = hits[0].point;
        this.onWaypoint?.(Number(pt.x.toFixed(2)), Number((-pt.z).toFixed(2)));
      }
    });

    document.addEventListener("visibilitychange", () => {
      if (document.hidden) this.stop();
      else if (this.active) this.start();
    });
  }

  async loadMeshes() {
    const [entries, collisions] = await Promise.all([
      apiJson("/api/scene/meshes"),
      apiJson("/api/scene/collisions"),
    ]);
    const loader = new STLLoader();
    const meshCache = new Map();

    const ensureBodyGroup = (name) => {
      if (!this.bodyGroups.has(name)) {
        const grp = new THREE.Group();
        this.scene.add(grp);
        this.bodyGroups.set(name, grp);
      }
      return this.bodyGroups.get(name);
    };

    const uniqueMeshes = [...new Set(entries.map((e) => e.mesh).filter(Boolean))];
    await Promise.all(
      uniqueMeshes.map((meshName) => {
        const p = new Promise((resolve) => {
          loader.load(
            `/api/assets/${encodeURIComponent(meshName)}`,
            (g) => {
              g.computeVertexNormals();
              resolve(g);
            },
            undefined,
            () => resolve(null),
          );
        });
        meshCache.set(meshName, p);
        return p;
      }),
    );

    for (const e of entries) {
      const grp = ensureBodyGroup(e.body);
      const geom = e.mesh && meshCache.has(e.mesh) ? await meshCache.get(e.mesh) : null;
      if (!geom) continue;
      const rgba = e.rgba || [0.85, 0.85, 0.85, 1.0];
      const mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(rgba[0], rgba[1], rgba[2]),
        roughness: 0.42,
        metalness: 0.1,
      });
      this.visualMaterials.push(mat);
      const m = new THREE.Mesh(geom, mat);
      m.castShadow = !this.isSoftwareGl;
      m.receiveShadow = true;
      m.position.set(e.pos[0], e.pos[1], e.pos[2]);
      m.quaternion.set(e.quat[1], e.quat[2], e.quat[3], e.quat[0]);
      grp.add(m);
    }

    const colMat = new THREE.MeshBasicMaterial({
      color: 0x34c77b,
      wireframe: true,
      transparent: true,
      opacity: 0.55,
    });
    for (const c of collisions) {
      const grp = ensureBodyGroup(c.body);
      let geom = null;
      const s = c.size || [0.01, 0.01, 0.01];
      if (c.type === "box") geom = new THREE.BoxGeometry(s[0] * 2, s[1] * 2, s[2] * 2);
      else if (c.type === "sphere") geom = new THREE.SphereGeometry(s[0], 12, 12);
      else if (c.type === "capsule") {
        geom = new THREE.CapsuleGeometry(s[0], s[1] * 2, 6, 12);
        geom.rotateX(Math.PI / 2);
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
      cm.visible = this.vis.collisions;
      grp.add(cm);
      this.collisionMeshes.push(cm);
    }

    this.applyVisFlags();
  }

  setVis(key, value) {
    this.vis[key] = Boolean(value);
    this.applyVisFlags();
  }

  applyVisFlags() {
    this.contactGroup.visible = this.vis.contacts;
    this.comGroup.visible = this.vis.com;
    this.jointAxesGroup.visible = this.vis.axes;
    this.tofGroup.visible = this.vis.tof;
    this.trailLine.visible = this.vis.trail;
    for (const m of this.collisionMeshes) m.visible = this.vis.collisions;
    for (const mat of this.visualMaterials) {
      mat.transparent = this.vis.xray;
      mat.opacity = this.vis.xray ? 0.25 : 1.0;
      mat.depthWrite = !this.vis.xray;
      mat.wireframe = this.vis.wireframe;
      mat.needsUpdate = true;
    }
  }

  clearTrail() {
    this.trailPoints.length = 0;
    this.trailGeo.setDrawRange(0, 0);
  }

  updateFrame(f) {
    if (f.bodies) {
      for (const b of f.bodies) {
        const grp = this.bodyGroups.get(b.name);
        if (!grp) continue;
        const p = mjPosToThree(b.pos);
        grp.position.copy(p);
        grp.quaternion.copy(mjQuatToThree(b.quat));
        if (b.name.includes("trunk") || b.name.includes("base")) {
          this.duckCenter.copy(p);
        }
      }
    }

    const wp = f.companion?.target_xy;
    if (wp && wp.length === 2) {
      this.waypointGroup.visible = true;
      this.waypointGroup.position.set(wp[0], 0, -wp[1]);
    } else {
      this.waypointGroup.visible = false;
    }

    this._updateOverlays(f);
  }

  _updateOverlays(f) {
    const mv = f.mujoco_vis;
    if (!mv) return;

    if (this.vis.contacts) {
      const cons = mv.contacts || [];
      for (let i = 0; i < this.contactPool.length; i++) {
        const slot = this.contactPool[i];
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
            slot.arrow.setColor(mag > 8.0 ? 0xe55d54 : mag > 4.0 ? 0xe6922e : 0x34c77b);
          } else {
            slot.arrow.visible = false;
          }
        } else {
          slot.disc.visible = false;
          slot.arrow.visible = false;
        }
      }
    }

    if (this.vis.com && mv.com) {
      const c3 = mjPosToThree(mv.com);
      this.comSphere.position.copy(c3);
      this.comFloorRing.position.set(c3.x, 0.0025, c3.z);
      const pa = this.comPlumbGeo.attributes.position.array;
      pa[0] = c3.x; pa[1] = 0.002; pa[2] = c3.z;
      pa[3] = c3.x; pa[4] = c3.y; pa[5] = c3.z;
      this.comPlumbGeo.attributes.position.needsUpdate = true;

      const fl = mv.foot_soles?.left;
      const fr = mv.foot_soles?.right;
      if (fl && fr) {
        const l3 = mjPosToThree(fl);
        const r3 = mjPosToThree(fr);
        const pad = 0.032;
        const sa = this.supportPolyGeo.attributes.position.array;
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
        this.supportPolyGeo.attributes.position.needsUpdate = true;
        const minX = Math.min(l3.x, r3.x) - pad;
        const maxX = Math.max(l3.x, r3.x) + pad;
        const minZ = Math.min(l3.z, r3.z) - pad;
        const maxZ = Math.max(l3.z, r3.z) + pad;
        const inside = c3.x >= minX && c3.x <= maxX && c3.z >= minZ && c3.z <= maxZ;
        this.comFloorRing.material.color.setHex(inside ? 0x34c77b : 0xe55d54);
        this.supportPolyLine.material.color.setHex(inside ? 0x34c77b : 0xe6922e);
      }
    }

    if (this.vis.axes && mv.joint_axes) {
      const up = new THREE.Vector3(0, 1, 0);
      for (let i = 0; i < this.jointAxisPool.length; i++) {
        const slot = this.jointAxisPool[i];
        const ja = mv.joint_axes[i];
        if (!ja) {
          slot.rod.visible = false;
          continue;
        }
        slot.rod.visible = true;
        slot.rod.position.copy(mjPosToThree(ja.anchor));
        slot.rod.quaternion.setFromUnitVectors(up, mjVecToThree(ja.axis).normalize());
        slot.mat.color.setHex(ja.torque_ratio > 0.78 ? 0xe55d54 : ja.torque_ratio > 0.45 ? 0xe6922e : 0x5aa9fa);
      }
    }

    if (this.vis.tof && mv.tof_site && f.tof && f.tof.length === 8) {
      const origin = mjPosToThree(mv.tof_site.pos);
      const xm = mv.tof_site.xmat;
      const fovRad = (45 * Math.PI) / 180;
      let k = 0;
      for (let r = 0; r < 8; r++) {
        const vAng = ((r - 3.5) / 7) * fovRad;
        for (let c = 0; c < 8; c++) {
          const hAng = ((c - 3.5) / 7) * fovRad;
          const lx = 1.0;
          const ly = -Math.tan(hAng);
          const lz = -Math.tan(vAng);
          const norm = Math.hypot(lx, ly, lz);
          const rx = lx / norm;
          const ry = ly / norm;
          const rz = lz / norm;
          const wx = xm[0] * rx + xm[1] * ry + xm[2] * rz;
          const wy = xm[3] * rx + xm[4] * ry + xm[5] * rz;
          const wz = xm[6] * rx + xm[7] * ry + xm[8] * rz;
          const dist = Math.min(2.2, Number(f.tof[r][c]) || 1.0);
          const end = origin.clone().addScaledVector(mjVecToThree([wx, wy, wz]), dist);
          this.tofRayPositions[k * 6 + 0] = origin.x;
          this.tofRayPositions[k * 6 + 1] = origin.y;
          this.tofRayPositions[k * 6 + 2] = origin.z;
          this.tofRayPositions[k * 6 + 3] = end.x;
          this.tofRayPositions[k * 6 + 4] = end.y;
          this.tofRayPositions[k * 6 + 5] = end.z;
          this.tofDotPositions[k * 3 + 0] = end.x;
          this.tofDotPositions[k * 3 + 1] = end.y;
          this.tofDotPositions[k * 3 + 2] = end.z;
          k += 1;
        }
      }
      this.tofRayGeo.attributes.position.needsUpdate = true;
      this.tofDotGeo.attributes.position.needsUpdate = true;
    }

    if (f.duck_pos_xy) {
      const p3 = new THREE.Vector3(f.duck_pos_xy[0], 0.004, -f.duck_pos_xy[1]);
      const last = this.trailPoints[this.trailPoints.length - 1];
      if (!last || last.distanceToSquared(p3) > 0.00025) {
        this.trailPoints.push(p3);
        if (this.trailPoints.length > this.maxTrailPts) this.trailPoints.shift();
        for (let i = 0; i < this.trailPoints.length; i++) {
          this.trailPositions[i * 3 + 0] = this.trailPoints[i].x;
          this.trailPositions[i * 3 + 1] = this.trailPoints[i].y;
          this.trailPositions[i * 3 + 2] = this.trailPoints[i].z;
        }
        this.trailGeo.setDrawRange(0, this.trailPoints.length);
        this.trailGeo.attributes.position.needsUpdate = true;
      }
    }
  }

  toggleRecording() {
    if (this.recorder && this.recorder.state === "recording") {
      this.recorder.stop();
      this.onRecordChange?.(false);
      return false;
    }
    const stream = this.canvas.captureStream(30);
    this.recordedChunks = [];
    this.recorder = new MediaRecorder(stream, { mimeType: "video/webm" });
    this.recorder.ondataavailable = (e) => {
      if (e.data.size > 0) this.recordedChunks.push(e.data);
    };
    this.recorder.onstop = () => {
      const blob = new Blob(this.recordedChunks, { type: "video/webm" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `margot-sim-${Date.now()}.webm`;
      a.click();
    };
    this.recorder.start();
    this.onRecordChange?.(true);
    return true;
  }

  resize() {
    if (!this.wrap) return;
    const w = Math.max(this.wrap.clientWidth || 640, 260);
    const h = Math.max(this.wrap.clientHeight || 400, 240);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  setActive(active) {
    this.active = Boolean(active);
    if (this.active) {
      this.start();
      setTimeout(() => this.resize(), 20);
    } else {
      this.stop();
    }
  }

  start() {
    if (this.rafId !== null || document.hidden || !this.active) return;
    this.rafId = requestAnimationFrame(() => this._tick());
  }

  stop() {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  _tick() {
    this.rafId = null;
    if (document.hidden || !this.active) return;
    this.rafId = requestAnimationFrame(() => this._tick());

    const now = performance.now();
    if (this.isSoftwareGl && now - (this._lastRenderMs || 0) < 66) {
      return;
    }
    this._lastRenderMs = now;

    if (this.waypointGroup.visible && !this.reducedMotion) {
      const s = 1.0 + 0.1 * Math.sin(now * 0.005);
      this.wpRing.scale.set(s, s, 1);
    }

    const c = this.duckCenter;
    if (this.camMode === "follow") {
      this.controls.target.lerp(c, 0.14);
      this.camera.position.lerp(c.clone().add(new THREE.Vector3(0.55, 0.28, 0.42)), 0.08);
    } else if (this.camMode === "front") {
      this.controls.target.lerp(c, 0.2);
      this.camera.position.lerp(c.clone().add(new THREE.Vector3(0.55, 0.12, 0.0)), 0.12);
    } else if (this.camMode === "side") {
      this.controls.target.lerp(c, 0.2);
      this.camera.position.lerp(c.clone().add(new THREE.Vector3(0.0, 0.14, 0.6)), 0.12);
    } else if (this.camMode === "top") {
      this.controls.target.lerp(c, 0.2);
      this.camera.position.lerp(c.clone().add(new THREE.Vector3(0.02, 0.95, 0.02)), 0.12);
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
