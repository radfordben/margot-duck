// MargotDuck Firebase Hosting Skill Showcase + Optional Auth/Firestore Owner Sync.
// Uses safe DOM construction (no innerHTML with untrusted data), IntersectionObserver
// video playback, native <dialog closedby="any">, and modular Firebase v11 ESM SDK.

const state = {
  skills: [],
  runs: [],
  rehearsal: null,
  arena: null,
  wasmPolicies: [],
  sim: null,
  filter: "all",
  fb: null, // { auth, db, user, notesBySkill }
};

const $ = (sel) => document.querySelector(sel);

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "className") node.className = v;
    else if (k === "textContent") node.textContent = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, String(v));
  }
  for (const child of children) {
    if (typeof child === "string") node.appendChild(document.createTextNode(child));
    else if (child) node.appendChild(child);
  }
  return node;
}

let toastTimer = null;
function showToast(msg) {
  const toast = $("#toast");
  toast.textContent = msg;
  if (!toast.matches(":popover-open")) toast.showPopover();
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    if (toast.matches(":popover-open")) toast.hidePopover();
  }, 2400);
}

async function copyText(text, label) {
  try {
    await navigator.clipboard.writeText(text);
    showToast(`Copied ${label}`);
  } catch {
    showToast("Clipboard unavailable");
  }
}

function verdictBadge(verdict) {
  const v = (verdict || "INFO").toUpperCase();
  const cls = v === "PASS" ? "badge-pass" : v === "FAIL" ? "badge-fail" : "badge-warn";
  return el("span", { className: `badge ${cls}`, textContent: v });
}

const videoObserver = new IntersectionObserver(
  (entries) => {
    for (const entry of entries) {
      const vid = entry.target;
      if (entry.isIntersecting) {
        if (!vid.src && vid.dataset.src) vid.src = vid.dataset.src;
        vid.play().catch(() => {});
      } else {
        vid.pause();
      }
    }
  },
  { threshold: 0.2 },
);

function renderSkills() {
  const grid = $("#skill-grid");
  const filtered = state.skills.filter((s) => {
    if (state.filter === "pass") return (s.eval?.verdict || "").toUpperCase() === "PASS";
    if (state.filter === "s0") return Boolean(s.is_s0);
    return true;
  });

  const cards = filtered.map((skill) => {
    const ev = skill.eval || {};
    const mediaBox = el("div", { className: "skill-media" });
    if (skill.preview_mp4) {
      const vid = el("video", {
        muted: "",
        loop: "",
        playsinline: "",
        preload: "none",
        "data-src": skill.preview_mp4,
        "aria-label": `${skill.name} MuJoCo preview`,
      });
      vid.muted = true;
      vid.loop = true;
      vid.playsInline = true;
      mediaBox.appendChild(vid);
      videoObserver.observe(vid);
    }

    const survivalStr =
      ev.survival_rate !== undefined && ev.survival_rate !== null
        ? `${Math.round(ev.survival_rate * 100)}%`
        : skill.is_s0
          ? "21 emo"
          : "-";
    const torqueStr =
      ev.peak_torque_nm !== undefined && ev.peak_torque_nm !== null
        ? `${Number(ev.peak_torque_nm).toFixed(2)} Nm`
        : "-";
    const impactStr =
      ev.peak_impact_az !== undefined && ev.peak_impact_az !== null
        ? `${Number(ev.peak_impact_az).toFixed(1)} m/s²`
        : "-";

    const noteData = state.fb?.notesBySkill?.get(skill.name);
    const titlePrefix = noteData?.favorite ? "★ " : "";

    return el("article", { className: "skill-card" }, [
      mediaBox,
      el("div", { className: "skill-body" }, [
        el("div", { className: "skill-head" }, [
          el("h3", { className: "skill-title", textContent: `${titlePrefix}${skill.name}` }),
          verdictBadge(ev.verdict),
        ]),
        el("p", { className: "skill-desc", textContent: skill.description || "Custom MicroDuck ONNX policy" }),
        el("div", { className: "metrics-row" }, [
          el("div", { className: "metric-cell" }, [
            el("span", { textContent: "Survival" }),
            el("strong", { textContent: survivalStr }),
          ]),
          el("div", { className: "metric-cell" }, [
            el("span", { textContent: "Peak Torque" }),
            el("strong", { textContent: torqueStr }),
          ]),
          el("div", { className: "metric-cell" }, [
            el("span", { textContent: "Impact |az|" }),
            el("strong", { textContent: impactStr }),
          ]),
        ]),
        el("div", { className: "card-actions" }, [
          skill.wasm_playable
            ? el("button", {
                type: "button",
                className: "btn btn-primary btn-sm",
                textContent: "Run in 3D Sim",
                onclick: () => openInWasmSim(skill.name),
              })
            : null,
          el("button", {
            type: "button",
            className: skill.wasm_playable ? "btn btn-sm" : "btn btn-primary btn-sm",
            textContent: "Inspect & Notes",
            onclick: () => openSkillDialog(skill),
          }),
          el("button", {
            type: "button",
            className: "btn btn-sm",
            textContent: "Copy View Cmd",
            onclick: () => copyText(skill.view_cmd, "margot view command"),
          }),
          el("button", {
            type: "button",
            className: "btn btn-sm",
            textContent: "Copy Deploy",
            onclick: () => copyText(skill.deploy_cmd, "deploy command"),
          }),
        ]),
      ]),
    ]);
  });

  grid.replaceChildren(...cards);
}

function openSkillDialog(skill) {
  const dlg = $("#skill-dialog");
  $("#dialog-title").textContent = `${skill.name} (${skill.obs_dim}D -> ${skill.action_dim}D)`;
  const body = $("#dialog-body");
  const nodes = [
    el("p", { className: "skill-desc", textContent: skill.description || "" }),
    el("div", {}, [
      el("span", { className: "kpi-label", textContent: "Local MuJoCo viewer command" }),
      el("code", { className: "code-line", textContent: skill.view_cmd }),
    ]),
    el("div", {}, [
      el("span", { className: "kpi-label", textContent: "Hardware deploy command" }),
      el("code", { className: "code-line", textContent: skill.deploy_cmd }),
    ]),
  ];

  const scenarios = skill.eval?.scenarios || [];
  if (scenarios.length > 0) {
    const rows = scenarios.map((sc) =>
      el("tr", {}, [
        el("td", { textContent: sc.name }),
        el("td", { textContent: sc.survived ? "PASS" : "FALL" }),
        el("td", { textContent: `${Number(sc.peak_torque_nm || 0).toFixed(2)} Nm` }),
        el("td", { textContent: `${Number(sc.peak_impact_az || 0).toFixed(1)} m/s²` }),
      ]),
    );
    nodes.push(
      el("div", { className: "table-wrap" }, [
        el("table", { className: "data-table" }, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", { textContent: "BAM M6 Scenario" }),
              el("th", { textContent: "Survived" }),
              el("th", { textContent: "Peak Torque" }),
              el("th", { textContent: "Peak |az|" }),
            ]),
          ]),
          el("tbody", {}, rows),
        ]),
      ]),
    );
  }

  // Optional owner Cloud Firestore note form (enforced by firestore.rules)
  if (state.fb?.user) {
    const existing = state.fb.notesBySkill.get(skill.name) || {
      favorite: false,
      hardwareStatus: "rehearsed",
      note: "",
    };
    const favInput = el("input", { type: "checkbox" });
    favInput.checked = Boolean(existing.favorite);
    const statusSel = el("select", {}, [
      ...["untested", "rehearsed", "deployed", "blocked"].map((opt) => {
        const o = el("option", { value: opt, textContent: opt });
        if (opt === existing.hardwareStatus) o.selected = true;
        return o;
      }),
    ]);
    const noteArea = el("textarea", { rows: "3", maxlength: "1000", placeholder: "Hardware observation notes..." });
    noteArea.value = existing.note || "";

    const form = el(
      "form",
      {
        className: "note-form",
        onsubmit: async (ev) => {
          ev.preventDefault();
          await saveSkillNote(skill.name, {
            favorite: favInput.checked,
            hardwareStatus: statusSel.value,
            note: noteArea.value.trim(),
          });
        },
      },
      [
        el("strong", { textContent: "Owner Cloud Firestore Note" }),
        el("label", {}, [favInput, " Pin as favorite skill"]),
        el("label", {}, ["Hardware status: ", statusSel]),
        noteArea,
        el("button", { type: "submit", className: "btn btn-primary btn-sm", textContent: "Save to Firestore" }),
      ],
    );
    nodes.push(form);
  } else {
    nodes.push(
      el("p", {
        className: "hint",
        textContent:
          "Sign in with Google (after adding firebase-config.json) to sync per-skill favorites and hardware notes to Cloud Firestore.",
      }),
    );
  }

  body.replaceChildren(...nodes);
  dlg.showModal();
}

function renderCurve() {
  const runId = $("#sel-run").value;
  const metric = $("#sel-metric").value;
  const run = state.runs.find((r) => r.id === runId);
  const svg = $("#curve-svg");
  const summary = $("#curve-summary");

  if (!run || !run.points || run.points.length === 0) {
    svg.replaceChildren();
    summary.textContent = "No points recorded for this run.";
    return;
  }

  const pts = run.points
    .map((p, i) => ({ x: Number(p.step ?? p.iter ?? i), y: Number(p[metric]) }))
    .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));

  if (pts.length < 2) {
    svg.replaceChildren();
    summary.textContent = `Metric "${metric}" is not present in ${run.name}.`;
    return;
  }

  const minX = pts[0].x;
  const maxX = pts[pts.length - 1].x || 1;
  const minY = Math.min(...pts.map((p) => p.y));
  const maxY = Math.max(...pts.map((p) => p.y));
  const spanY = Math.max(maxY - minY, 1e-6);

  const w = 900;
  const h = 260;
  const pad = 24;
  const pathPts = pts
    .map((p) => {
      const px = pad + ((p.x - minX) / Math.max(maxX - minX, 1)) * (w - 2 * pad);
      const py = h - pad - ((p.y - minY) / spanY) * (h - 2 * pad);
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    })
    .join(" ");

  const svgNS = "http://www.w3.org/2000/svg";
  const poly = document.createElementNS(svgNS, "polyline");
  poly.setAttribute("fill", "none");
  poly.setAttribute("stroke", "#f59e0b");
  poly.setAttribute("stroke-width", "2.5");
  poly.setAttribute("points", pathPts);
  svg.replaceChildren(poly);

  const first = pts[0].y;
  const last = pts[pts.length - 1].y;
  summary.textContent = `${run.name} · ${metric}: start ${first.toFixed(3)} -> end ${last.toFixed(3)} (min ${minY.toFixed(3)}, max ${maxY.toFixed(3)}, ${pts.length} pts)`;
}

function renderFleet() {
  const tbody = $("#fleet-table tbody");
  const bundles = state.rehearsal?.bundles || [];
  const rows = bundles.map((b) =>
    el("tr", {}, [
      el("td", { textContent: b.name }),
      el("td", { textContent: b.contract || "61D -> 14D" }),
      el("td", {}, [verdictBadge(b.verdict)]),
      el("td", { textContent: b.hardware_ready ? "Ready" : "Blocked" }),
      el("td", {}, [
        el("button", {
          type: "button",
          className: "btn btn-sm",
          textContent: "Copy Deploy",
          onclick: () => copyText(b.deploy_cmd, `${b.name} deploy cmd`),
        }),
        " ",
        b.hf_publish_cmd
          ? el("button", {
              type: "button",
              className: "btn btn-sm",
              textContent: "Copy HF Push",
              onclick: () => copyText(b.hf_publish_cmd, `${b.name} HF publish cmd`),
            })
          : null,
      ]),
    ]),
  );
  tbody.replaceChildren(...rows);
}

async function initOptionalFirebase() {
  let cfg = null;
  try {
    const res = await fetch("./firebase-config.json", { cache: "no-store" });
    if (!res.ok) return;
    cfg = await res.json();
    if (!cfg?.apiKey || cfg.apiKey.startsWith("YOUR_")) return;
  } catch {
    return;
  }

  try {
    const { initializeApp } = await import("https://www.gstatic.com/firebasejs/11.0.2/firebase-app.js");
    const { getAuth, GoogleAuthProvider, signInWithPopup, signOut, onAuthStateChanged } = await import(
      "https://www.gstatic.com/firebasejs/11.0.2/firebase-auth.js"
    );
    const { getFirestore, collection, doc, getDocs, setDoc, serverTimestamp } = await import(
      "https://www.gstatic.com/firebasejs/11.0.2/firebase-firestore.js"
    );

    const app = initializeApp(cfg);
    const auth = getAuth(app);
    const db = getFirestore(app);
    state.fb = {
      auth,
      db,
      user: null,
      notesBySkill: new Map(),
      firestoreFns: { collection, doc, getDocs, setDoc, serverTimestamp },
    };

    const btnAuth = $("#btn-auth");
    const statusPill = $("#firebase-status");
    btnAuth.hidden = false;

    btnAuth.addEventListener("click", async () => {
      if (state.fb.user) {
        await signOut(auth);
      } else {
        await signInWithPopup(auth, new GoogleAuthProvider());
      }
    });

    onAuthStateChanged(auth, async (user) => {
      state.fb.user = user;
      state.fb.notesBySkill.clear();
      if (user) {
        statusPill.textContent = `Firestore synced · ${user.displayName || user.email}`;
        btnAuth.textContent = "Sign out";
        const snap = await getDocs(collection(db, "users", user.uid, "skillNotes"));
        snap.forEach((d) => state.fb.notesBySkill.set(d.id, d.data()));
      } else {
        statusPill.textContent = "Firebase ready · Signed out";
        btnAuth.textContent = "Sign in with Google";
      }
      renderSkills();
    });
  } catch {
    // Keep static mode if Firebase SDK cannot load offline
  }
}

async function saveSkillNote(skillId, payload) {
  if (!state.fb?.user) return;
  const { db, user, firestoreFns } = state.fb;
  const ref = firestoreFns.doc(db, "users", user.uid, "skillNotes", skillId);
  const docData = {
    uid: user.uid,
    skillId,
    favorite: Boolean(payload.favorite),
    hardwareStatus: payload.hardwareStatus,
    note: payload.note,
    updatedAt: firestoreFns.serverTimestamp(),
  };
  await firestoreFns.setDoc(ref, docData, { merge: false });
  state.fb.notesBySkill.set(skillId, docData);
  renderSkills();
  showToast(`Saved Firestore note for ${skillId}`);
}

function renderArena() {
  const card = $("#arena-card");
  const tbody = $("#arena-table tbody");
  const results = state.arena?.results || [];
  if (!results.length) {
    card.hidden = true;
    return;
  }
  card.hidden = false;
  const meta = $("#arena-meta");
  if (meta && state.arena?.scorer) {
    meta.textContent = `${state.arena.scorer} · ${state.arena.platform || "MuJoCo 3.10"}`;
  }
  const rows = results.map((r) => {
    const seedsFinished = Number(r.seeds_finished ?? 0);
    const allFinished = seedsFinished === 5 && r.score !== null && r.score !== undefined;
    const scoreText =
      seedsFinished > 0 && r.score !== null && r.score !== undefined
        ? `${Number(r.score).toFixed(3)} s`
        : "DNF";
    const vxText =
      r.command_vx !== null && r.command_vx !== undefined ? `${Number(r.command_vx).toFixed(2)} m/s` : "-";
    const seedCls = allFinished ? "badge-pass" : seedsFinished > 0 ? "badge-warn" : "badge-fail";
    return el("tr", {}, [
      el("td", { textContent: r.bundle }),
      el("td", { textContent: r.event || r.event_id || "-" }),
      el("td", {}, [el("span", { className: `badge ${seedCls}`, textContent: `${seedsFinished}/5` })]),
      el("td", { textContent: scoreText }),
      el("td", { textContent: vxText }),
    ]);
  });
  tbody.replaceChildren(...rows);
}

function activateTab(tabId) {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  for (const t of tabs) {
    const active = t.id === tabId;
    t.classList.toggle("active", active);
    t.setAttribute("aria-selected", String(active));
    t.tabIndex = active ? 0 : -1;
    const panel = document.getElementById(t.getAttribute("aria-controls"));
    if (panel) panel.hidden = !active;
  }
}

function renderWasmPolicyControls() {
  const sel = $("#sel-sim-policy");
  const chips = $("#sim-chips");
  if (!sel || !chips) return;

  sel.replaceChildren(
    ...state.wasmPolicies.map((p) =>
      el("option", { value: p.name, textContent: `${p.name} (${p.kind})` }),
    ),
  );
  if (state.wasmPolicies.some((p) => p.name === "velstand-colab")) {
    sel.value = "velstand-colab";
  }

  const chipButtons = state.wasmPolicies.map((p) =>
    el("button", {
      type: "button",
      className: "btn btn-sm",
      "data-sim-policy": p.name,
      textContent: p.name.replace(/-colab$/, ""),
      onclick: () => launchOrSwapWasmSim(p.name),
    }),
  );
  chips.replaceChildren(...chipButtons);
}

function highlightActiveSimChip(name) {
  for (const btn of document.querySelectorAll("[data-sim-policy]")) {
    btn.classList.toggle("active", btn.dataset.simPolicy === name);
  }
}

async function launchOrSwapWasmSim(policyName = null) {
  const btnLaunch = $("#btn-sim-launch");
  const sel = $("#sel-sim-policy");
  const btnPause = $("#btn-sim-pause");
  const btnReset = $("#btn-sim-reset");
  const btnBall = $("#btn-sim-ball");
  const btnSit = $("#btn-sim-sit");

  try {
    if (!state.sim) {
      btnLaunch.disabled = true;
      btnLaunch.textContent = "Loading WASM...";
      const { MargotWasmSimulator } = await import("./wasm-sim.js");
      state.sim = new MargotWasmSimulator({
        panel: $("#panel-sim"),
        viewport: $("#sim-viewport"),
        status: $("#sim-status"),
        policySelect: sel,
        pauseBtn: btnPause,
        sitBtn: btnSit,
        statTime: $("#sim-stat-time"),
        statZ: $("#sim-stat-z"),
        statTilt: $("#sim-stat-tilt"),
        statPerf: $("#sim-stat-perf"),
      });
      await state.sim.init(policyName || sel.value || null);
      btnLaunch.textContent = "3D Physics Active";
      sel.disabled = false;
      btnPause.disabled = false;
      btnReset.disabled = false;
      btnBall.disabled = false;
    } else if (policyName) {
      await state.sim.selectPolicy(policyName);
      state.sim.start();
    } else {
      state.sim.start();
    }
    if (state.sim?.activePolicy) {
      highlightActiveSimChip(state.sim.activePolicy.name);
    }
  } catch (err) {
    btnLaunch.disabled = false;
    btnLaunch.textContent = "Retry 3D Physics";
    $("#sim-status").textContent = `Init failed: ${err?.message || err}`;
    showToast(`3D Sim error: ${err?.message || err}`);
  }
}

async function openInWasmSim(policyName) {
  activateTab("tab-sim");
  await launchOrSwapWasmSim(policyName);
}

function wireWasmControls() {
  $("#btn-sim-launch")?.addEventListener("click", () => launchOrSwapWasmSim($("#sel-sim-policy")?.value || null));
  $("#sel-sim-policy")?.addEventListener("change", (ev) => launchOrSwapWasmSim(ev.target.value));
  $("#btn-sim-pause")?.addEventListener("click", () => state.sim?.togglePause());
  $("#btn-sim-reset")?.addEventListener("click", () => {
    const active = state.sim?.activePolicy?.name || "";
    const withBall = active === "kick-right-colab" || active === "kick-left-colab";
    const ballSide = active === "kick-right-colab" ? -0.045 : active === "kick-left-colab" ? 0.045 : 0;
    state.sim?.resetDuck({ withBall, ballSide });
  });
  $("#btn-sim-ball")?.addEventListener("click", () => state.sim?.placeBall({ nearDuck: true, side: 0 }));
  $("#btn-sim-sit")?.addEventListener("click", () => state.sim?.toggleSitStand());

  for (const btn of document.querySelectorAll("[data-twist]")) {
    const [vx, vy, vyaw] = btn.dataset.twist.split(",").map(Number);
    const apply = () => state.sim?.setDpadTwist(vx, vy, vyaw);
    const clear = () => state.sim?.setDpadTwist(0, 0, 0);
    btn.addEventListener("pointerdown", apply);
    btn.addEventListener("pointerup", clear);
    btn.addEventListener("pointerleave", clear);
    btn.addEventListener("click", apply);
  }

  $("#btn-copy-fleet-push")?.addEventListener("click", () =>
    copyText(
      "HF_TOKEN=hf_... uv run margot publish-fleet --hf-user radfordben --push",
      "Hugging Face fleet push command",
    ),
  );
}

function applyTheme(theme) {
  const next = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try {
    localStorage.setItem("margot_theme", next);
  } catch {
    // ignore storage restrictions
  }
  const btn = $("#btn-theme-toggle");
  if (btn) btn.textContent = next === "light" ? "Obsidian" : "Daylight";
  state.sim?.applyTheme?.(next);
}

function wireNavigation() {
  applyTheme(localStorage.getItem("margot_theme") || "dark");
  $("#btn-theme-toggle")?.addEventListener("click", () => {
    const cur = document.documentElement.dataset.theme === "light" ? "light" : "dark";
    applyTheme(cur === "light" ? "dark" : "light");
  });

  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => activateTab(tab.id));
  });

  const filterBtns = Array.from(document.querySelectorAll("[data-filter]"));
  filterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.filter = btn.dataset.filter;
      for (const b of filterBtns) {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-pressed", String(active));
      }
      renderSkills();
    });
  });

  $("#sel-run").addEventListener("change", renderCurve);
  $("#sel-metric").addEventListener("change", renderCurve);
  wireWasmControls();
}

async function boot() {
  wireNavigation();
  const [catRes, runsRes, rehRes, arenaRes, simManifestRes] = await Promise.all([
    fetch("./data/catalog.json"),
    fetch("./data/runs.json"),
    fetch("./data/rehearsal.json"),
    fetch("./data/arena_scores.json").catch(() => null),
    fetch("./sim/policies/manifest.json").catch(() => null),
  ]);
  const cat = await catRes.json();
  const runs = await runsRes.json();
  const reh = await rehRes.json();
  if (arenaRes && arenaRes.ok) {
    state.arena = await arenaRes.json();
  }
  if (simManifestRes && simManifestRes.ok) {
    const simManifest = await simManifestRes.json();
    state.wasmPolicies = simManifest.policies || [];
  }

  state.skills = cat.skills || [];
  state.runs = runs.runs || [];
  state.rehearsal = reh;

  $("#kpi-skills").textContent = String(state.skills.length);
  $("#kpi-ready").textContent = `${reh.passing_bundles}/${reh.total_bundles}`;
  $("#kpi-runs").textContent = String(state.runs.length);
  $("#kpi-rpc").textContent = reh.socket_passed ? `PASS (${reh.socket_checks})` : "FAIL";

  const runSel = $("#sel-run");
  runSel.replaceChildren(
    ...state.runs.map((r) => el("option", { value: r.id, textContent: `${r.name} (${r.skill})` })),
  );

  renderSkills();
  renderWasmPolicyControls();
  renderCurve();
  renderArena();
  renderFleet();
  await initOptionalFirebase();
}

boot();
