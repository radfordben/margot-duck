// MargotDuck Skill Portal — Juice-1 Industrial Hardware UI + Live Client-Side MuJoCo WASM.
// Safe DOM construction (zero untrusted innerHTML), IntersectionObserver video playback,
// native <dialog closedby="any">, native popover toast, and optional Firebase Auth/Firestore sync.

const state = {
  view: "overview",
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
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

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

function verdictPill(verdict) {
  const v = (verdict || "INFO").toUpperCase();
  const cls = v === "PASS" ? "" : v === "FAIL" ? " is-fail" : " is-warn";
  return el("span", { className: `verdict-pill${cls}` }, [
    el("span", { className: "verdict-dot", "aria-hidden": "true" }),
    v,
  ]);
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

// ---------------------------------------------------------------------------
// Theme Switcher (Obsidian / Daylight rocker switch)
// ---------------------------------------------------------------------------
function applyTheme(theme) {
  const normalized = theme === "daylight" || theme === "light" ? "daylight" : "obsidian";
  document.documentElement.dataset.theme = normalized;
  try {
    localStorage.setItem("margot_portal_theme", normalized);
  } catch {
    // ignore storage errors
  }
  $("#btn-theme-obsidian")?.classList.toggle("is-active", normalized === "obsidian");
  $("#btn-theme-daylight")?.classList.toggle("is-active", normalized === "daylight");
  state.sim?.applyTheme?.(normalized === "daylight" ? "light" : "dark");
}

// ---------------------------------------------------------------------------
// Navigation (5 views: overview, skills, sim, curves, fleet)
// ---------------------------------------------------------------------------
function activateView(viewId) {
  const valid = ["overview", "skills", "sim", "curves", "fleet"];
  if (!valid.includes(viewId)) return;
  state.view = viewId;

  $$(".app-nav .nav-btn").forEach((btn) => {
    const active = btn.dataset.nav === viewId;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
    btn.setAttribute("tabindex", active ? "0" : "-1");
  });

  valid.forEach((v) => {
    const panel = $(`#view-${v}`);
    if (!panel) return;
    const active = v === viewId;
    panel.classList.toggle("is-active", active);
    panel.hidden = !active;
  });

  if (viewId === "sim" && state.sim?.initialized) {
    state.sim.start();
  } else if (viewId !== "sim" && state.sim?.running) {
    state.sim.pause();
  }
  window.scrollTo({ top: 0, behavior: "instant" });
}

// ---------------------------------------------------------------------------
// Skill Gallery (16 acquired skills with live looping MuJoCo MP4 previews)
// ---------------------------------------------------------------------------
function renderSkills() {
  const grid = $("#skill-grid");
  const filtered = state.skills.filter((s) => {
    if (state.filter === "pass") return (s.eval?.verdict || "").toUpperCase() === "PASS";
    if (state.filter === "s0") return Boolean(s.is_s0);
    return true;
  });

  const countLabel = $("#skill-count-label");
  if (countLabel) {
    countLabel.textContent = `SHOWING ${filtered.length} · BAM M6 VERDICT`;
  }

  const cards = filtered.map((skill) => {
    const ev = skill.eval || {};
    const preview = el("div", { className: "skill-preview" });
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
      preview.appendChild(vid);
      videoObserver.observe(vid);
    }

    preview.appendChild(
      el("div", { className: "preview-hud-top" }, [
        el("span", {
          className: "preview-tag",
          textContent: skill.is_s0 ? "S0 · 119D" : "MUJOCO 50 HZ",
        }),
        verdictPill(ev.verdict || (skill.is_s0 ? "S0" : "INFO")),
      ]),
    );

    const survivalStr =
      ev.survival_rate !== undefined && ev.survival_rate !== null
        ? `${Math.round(ev.survival_rate * 100)}%`
        : skill.is_s0
          ? "21 EMO"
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

    const actions = el("div", { className: "skill-actions" }, [
      skill.wasm_playable
        ? el("button", {
            type: "button",
            className: "cmd-chip is-primary",
            textContent: "Run 3D",
            onclick: () => launchSkillInSim(skill.name),
          })
        : el("button", {
            type: "button",
            className: "cmd-chip",
            disabled: true,
            textContent: skill.is_s0 ? "Hub Only" : "Hold",
          }),
      el("button", {
        type: "button",
        className: "cmd-chip",
        textContent: "Inspect",
        onclick: () => openSkillDialog(skill),
      }),
      el("button", {
        type: "button",
        className: "cmd-chip",
        textContent: "Copy View",
        onclick: () => copyText(skill.view_cmd, `${skill.name} view command`),
      }),
      el("button", {
        type: "button",
        className: "cmd-chip",
        textContent: "Copy Deploy",
        onclick: () => copyText(skill.deploy_cmd, `${skill.name} deploy command`),
      }),
    ]);

    return el("article", { className: "skill-card" }, [
      preview,
      el("div", { className: "skill-body" }, [
        el("div", { className: "skill-header" }, [
          el("div", { className: "skill-id-wrap" }, [
            el("h3", { className: "skill-id", textContent: `${titlePrefix}${skill.name.toUpperCase()}` }),
            skill.wasm_playable ? el("span", { className: "new-tag", textContent: "WASM" }) : null,
          ]),
        ]),
        el("p", { className: "skill-desc", textContent: skill.description || "Custom MicroDuck RL skill." }),
        el("div", { className: "skill-metrics" }, [
          el("div", { className: "metric-cell" }, [
            el("span", { className: "metric-val", textContent: survivalStr }),
            el("span", { className: "metric-lbl", textContent: "Survival" }),
          ]),
          el("div", { className: "metric-cell" }, [
            el("span", { className: "metric-val", textContent: torqueStr }),
            el("span", { className: "metric-lbl", textContent: "Peak Torque" }),
          ]),
          el("div", { className: "metric-cell" }, [
            el("span", { className: "metric-val", textContent: impactStr }),
            el("span", { className: "metric-lbl", textContent: "Impact |az|" }),
          ]),
        ]),
        actions,
      ]),
    ]);
  });

  grid.replaceChildren(...cards);
}

// ---------------------------------------------------------------------------
// Skill Inspector Modal (<dialog closedby="any">)
// ---------------------------------------------------------------------------
function openSkillDialog(skill) {
  const dlg = $("#skill-dialog");
  $("#dialog-title").textContent = skill.name.toUpperCase();
  const body = $("#dialog-body");
  const ev = skill.eval || {};
  const scenarios = Array.isArray(ev.scenarios) ? ev.scenarios : [];

  const nodes = [
    el("p", { className: "skill-desc", textContent: skill.description || "" }),
    el("div", { style: "display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:10px 0;" }, [
      verdictPill(ev.verdict || "INFO"),
      el("span", {
        className: "mono",
        style: "font-size:11px;color:var(--ink-secondary);",
        textContent: `${skill.obs_dim}D → ${skill.action_dim}D · ${skill.size_kb} KB · ${skill.kind}`,
      }),
    ]),
  ];

  if (skill.preview_mp4) {
    const vid = el("video", {
      src: skill.preview_mp4,
      controls: "",
      autoplay: "",
      loop: "",
      muted: "",
      playsinline: "",
      style: "width:100%;aspect-ratio:16/9;background:#0e0d0d;margin:8px 0;",
    });
    vid.muted = true;
    nodes.push(vid);
  }

  if (scenarios.length > 0) {
    const table = el("table", { className: "arena-table", style: "margin:8px 0;" }, [
      el("thead", {}, [
        el("tr", {}, [
          el("th", { textContent: "Scenario" }),
          el("th", { textContent: "Status" }),
          el("th", { textContent: "Peak τ" }),
          el("th", { textContent: "Impact |az|" }),
        ]),
      ]),
      el(
        "tbody",
        {},
        scenarios.map((sc) =>
          el("tr", {}, [
            el("td", { className: "arena-bench", textContent: sc.name }),
            el("td", {
              className: sc.survived ? "arena-pass" : "arena-muted",
              textContent: sc.survived ? "PASS" : "FAIL",
            }),
            el("td", { className: "arena-muted", textContent: `${Number(sc.peak_torque_nm || 0).toFixed(2)} Nm` }),
            el("td", { className: "arena-muted", textContent: `${Number(sc.peak_impact_az || 0).toFixed(1)} m/s²` }),
          ]),
        ),
      ),
    ]);
    nodes.push(table);
  }

  nodes.push(
    el("div", { style: "display:grid;gap:8px;margin-top:10px;" }, [
      el("div", {
        className: "cmd-box",
        textContent: skill.view_cmd,
        onclick: () => copyText(skill.view_cmd, "view command"),
      }),
      el("div", {
        className: "cmd-box",
        textContent: skill.deploy_cmd,
        onclick: () => copyText(skill.deploy_cmd, "deploy command"),
      }),
    ]),
  );

  if (skill.wasm_playable) {
    nodes.push(
      el("div", { style: "display:flex;justify-content:flex-end;margin-top:12px;" }, [
        el("button", {
          type: "button",
          className: "cmd-chip is-primary",
          textContent: "Run in Live 3D Sim",
          onclick: () => {
            dlg.close();
            launchSkillInSim(skill.name);
          },
        }),
      ]),
    );
  }

  // Optional Firebase Firestore owner note form
  if (state.fb?.user) {
    const existing = state.fb.notesBySkill.get(skill.name) || { favorite: false, note: "" };
    const favInput = el("input", { type: "checkbox" });
    favInput.checked = Boolean(existing.favorite);
    const noteBox = el("textarea", {
      rows: "3",
      placeholder: "Personal field test notes for this skill...",
    });
    noteBox.value = existing.note || "";

    const form = el(
      "form",
      {
        className: "note-form",
        onsubmit: async (evSubmit) => {
          evSubmit.preventDefault();
          await saveOwnerNote(skill.name, favInput.checked, noteBox.value.trim());
        },
      },
      [
        el("label", {}, [favInput, "Star as favorite skill"]),
        noteBox,
        el("button", { type: "submit", className: "cmd-chip is-primary", textContent: "Save Note to Firestore" }),
      ],
    );
    nodes.push(form);
  }

  body.replaceChildren(...nodes);
  dlg.showModal();
}

// ---------------------------------------------------------------------------
// Colab GPU Training Curves (SVG)
// ---------------------------------------------------------------------------
function renderCurve() {
  const runId = $("#sel-run").value;
  const metric = $("#sel-metric").value;
  const run = state.runs.find((r) => r.id === runId) || state.runs[0];
  const svg = $("#curve-svg");
  const summary = $("#curve-summary");

  if (!run || !Array.isArray(run.points) || run.points.length === 0) {
    svg.replaceChildren();
    summary.textContent = "No training points recorded for this run.";
    return;
  }

  const pts = run.points
    .map((pt, idx) => ({
      x: Number(pt.step ?? pt.timesteps ?? pt.iteration ?? pt.iter ?? idx),
      y: Number(pt[metric]),
    }))
    .filter((pt) => Number.isFinite(pt.x) && Number.isFinite(pt.y));

  if (pts.length < 2) {
    svg.replaceChildren();
    summary.textContent = `${run.name}: metric '${metric}' not logged for this run.`;
    return;
  }

  const W = 900;
  const H = 300;
  const pad = { t: 22, r: 24, b: 34, l: 64 };
  const xs = pts.map((p) => p.x);
  const ys = pts.map((p) => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs) || 1;
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanY = maxY - minY || 1;
  const sx = (x) => pad.l + ((x - minX) / (maxX - minX || 1)) * (W - pad.l - pad.r);
  const sy = (y) => H - pad.b - ((y - minY) / spanY) * (H - pad.t - pad.b);

  const svgNS = "http://www.w3.org/2000/svg";
  const makeSvg = (tag, attrs = {}, text = null) => {
    const n = document.createElementNS(svgNS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
    if (text !== null) n.textContent = text;
    return n;
  };

  const elems = [];
  for (let i = 0; i <= 4; i++) {
    const yVal = minY + (spanY * i) / 4;
    const py = sy(yVal);
    elems.push(
      makeSvg("line", {
        x1: pad.l,
        y1: py,
        x2: W - pad.r,
        y2: py,
        stroke: "var(--border-hairline)",
        "stroke-dasharray": "4 4",
      }),
    );
    elems.push(
      makeSvg(
        "text",
        {
          x: pad.l - 10,
          y: py + 4,
          "text-anchor": "end",
          fill: "var(--ink-secondary)",
          "font-size": "11",
          "font-family": "Geist Mono, monospace",
        },
        yVal.toFixed(2),
      ),
    );
  }

  const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
  elems.push(
    makeSvg("path", {
      d,
      fill: "none",
      stroke: "var(--accent-teal)",
      "stroke-width": "2.4",
      "stroke-linejoin": "round",
      "stroke-linecap": "round",
    }),
  );

  // Highlight peak point in international orange
  let peak = pts[0];
  for (const p of pts) if (p.y > peak.y) peak = p;
  elems.push(
    makeSvg("circle", {
      cx: sx(peak.x).toFixed(1),
      cy: sy(peak.y).toFixed(1),
      r: "5",
      fill: "var(--accent-orange)",
    }),
  );

  elems.push(
    makeSvg(
      "text",
      {
        x: pad.l,
        y: H - 10,
        fill: "var(--ink-secondary)",
        "font-size": "11",
        "font-family": "Geist Mono, monospace",
      },
      `STEP ${minX.toLocaleString()}`,
    ),
  );
  elems.push(
    makeSvg(
      "text",
      {
        x: W - pad.r,
        y: H - 10,
        "text-anchor": "end",
        fill: "var(--ink-secondary)",
        "font-size": "11",
        "font-family": "Geist Mono, monospace",
      },
      `STEP ${maxX.toLocaleString()}`,
    ),
  );

  svg.replaceChildren(...elems);
  const first = ys[0];
  const last = ys[ys.length - 1];
  summary.textContent = `${run.name.toUpperCase()} (${run.skill || "rl"}) · ${pts.length} pts · start ${first.toFixed(3)} → final ${last.toFixed(3)} · peak ${maxY.toFixed(3)} · ${run.accelerator || "Colab GPU"}`;
}

// ---------------------------------------------------------------------------
// Fleet & Official Arena Leaderboard
// ---------------------------------------------------------------------------
function renderArena() {
  const card = $("#arena-card");
  const tbody = $("#arena-table tbody");
  const arena = state.arena;
  if (!arena || !Array.isArray(arena.results) || arena.results.length === 0) {
    if (card) card.hidden = true;
    return;
  }
  if (card) card.hidden = false;
  if (arena.scorer) {
    $("#arena-meta").textContent = `${arena.scorer} · ${arena.platform || "MuJoCo 3.10"}`;
  }

  const rows = arena.results.map((r) => {
    const fin = Number(r.seeds_finished ?? 0);
    const seedCls = fin === 5 ? "arena-pass" : "arena-muted";
    const timeStr = fin > 0 && r.score != null ? `${Number(r.score).toFixed(3)}s` : "DNF";
    const vxStr = r.command_vx != null ? `${Number(r.command_vx).toFixed(2)} m/s` : "—";
    return el("tr", {}, [
      el("td", { className: "arena-run", textContent: String(r.bundle || "").toUpperCase() }),
      el("td", { className: "arena-bench", textContent: r.event || r.event_id || "-" }),
      el("td", { className: seedCls, textContent: `${fin}/5` }),
      el("td", { className: fin > 0 ? "arena-pass" : "arena-muted", textContent: timeStr }),
      el("td", { className: "arena-muted", textContent: vxStr }),
    ]);
  });
  tbody.replaceChildren(...rows);
}

function renderFleet() {
  const tbody = $("#fleet-table tbody");
  const bundles = state.rehearsal?.bundles || [];
  const rows = bundles.map((b) =>
    el("tr", {}, [
      el("td", { className: "arena-run", textContent: String(b.name || "").toUpperCase() }),
      el("td", { className: "arena-bench", textContent: b.contract }),
      el("td", {
        className: String(b.verdict || "").toUpperCase() === "PASS" ? "arena-pass" : "arena-muted",
        textContent: String(b.verdict || "INFO").toUpperCase(),
      }),
      el("td", {
        className: b.hardware_ready ? "arena-pass" : "arena-muted",
        textContent: b.hardware_ready ? "READY" : "HOLD",
      }),
      el("td", {}, [
        el("div", { className: "fleet-actions-cell" }, [
          el("button", {
            type: "button",
            className: "cmd-chip is-primary",
            textContent: "Copy Deploy",
            onclick: () => copyText(b.deploy_cmd, `${b.name} deploy command`),
          }),
          el("button", {
            type: "button",
            className: "cmd-chip",
            textContent: "Copy HF Push",
            onclick: () => copyText(b.hf_publish_cmd, `${b.name} HF publish command`),
          }),
        ]),
      ]),
    ]),
  );
  tbody.replaceChildren(...rows);
}

// ---------------------------------------------------------------------------
// Live Client-Side MuJoCo WASM + ONNX Runtime Web Simulator
// ---------------------------------------------------------------------------
function syncSimInspectorHeader(policyName) {
  const meta = state.wasmPolicies.find((p) => p.name === policyName);
  const idEl = $("#insp-policy-id");
  const descEl = $("#insp-policy-desc");
  if (idEl) idEl.textContent = (policyName || "VELSTAND-COLAB").toUpperCase();
  if (descEl) {
    descEl.textContent = meta
      ? `${meta.kind || "policy"} · ${meta.description || "61D → 14D at 50 Hz ONNX"}`
      : "61D → 14D · 50 Hz client-side ONNX Runtime Web";
  }
}

function renderWasmPolicyControls() {
  const sel = $("#sel-sim-policy");
  const chips = $("#sim-chips");
  if (!sel || !chips) return;

  sel.replaceChildren(
    ...state.wasmPolicies.map((p) =>
      el("option", { value: p.name, textContent: `${p.name.toUpperCase()} (${p.kind})` }),
    ),
  );
  const defaultPol = state.wasmPolicies.find((p) => p.name === "velstand-colab") || state.wasmPolicies[0];
  if (defaultPol) {
    sel.value = defaultPol.name;
    syncSimInspectorHeader(defaultPol.name);
  }

  chips.replaceChildren(
    ...state.wasmPolicies.map((p) =>
      el("button", {
        type: "button",
        className: `swap-chip${defaultPol && p.name === defaultPol.name ? " is-active" : ""}`,
        "data-sim-policy": p.name,
        textContent: p.name.replace(/-colab$/, ""),
        onclick: () => launchSkillInSim(p.name),
      }),
    ),
  );
}

function syncActiveSimChip(policyName) {
  $$("#sim-chips [data-sim-policy]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.simPolicy === policyName);
  });
  const sel = $("#sel-sim-policy");
  if (sel && policyName) sel.value = policyName;
  syncSimInspectorHeader(policyName);
}

async function ensureWasmSim(initialPolicyName = null) {
  if (!state.sim) {
    const { MargotWasmSimulator } = await import("./wasm-sim.js");
    state.sim = new MargotWasmSimulator({
      panel: $("#view-sim"),
      viewport: $("#sim-viewport"),
      status: $("#sim-status"),
      policySelect: $("#sel-sim-policy"),
      pauseBtn: $("#btn-sim-pause"),
      sitBtn: $("#btn-sim-sit"),
      statTime: $("#sim-stat-time"),
      statZ: $("#sim-stat-z"),
      statTilt: $("#sim-stat-tilt"),
      statPerf: $("#sim-stat-perf"),
    });
  }
  const launchBtn = $("#btn-sim-launch");
  if (!state.sim.initialized) {
    launchBtn.disabled = true;
    launchBtn.textContent = "Loading WASM...";
    try {
      await state.sim.init(initialPolicyName || $("#sel-sim-policy").value || "velstand-colab");
      $("#sel-sim-policy").disabled = false;
      $("#btn-sim-pause").disabled = false;
      $("#btn-sim-reset").disabled = false;
      $("#btn-sim-ball").disabled = false;
      launchBtn.textContent = "3D Physics Active";
      syncActiveSimChip(state.sim.activePolicy?.name);
    } catch (err) {
      console.error("WASM sim init failed:", err);
      $("#sim-status").textContent = `ERROR: ${err.message || err}`;
      launchBtn.disabled = false;
      launchBtn.textContent = "Retry 3D Physics";
      showToast("Failed to load browser MuJoCo WASM");
      throw err;
    }
  } else if (initialPolicyName && state.sim.activePolicy?.name !== initialPolicyName) {
    await state.sim.selectPolicy(initialPolicyName);
    syncActiveSimChip(initialPolicyName);
    if (!state.sim.running) state.sim.start();
  }
}

async function launchSkillInSim(policyName) {
  activateView("sim");
  syncActiveSimChip(policyName);
  await ensureWasmSim(policyName);
  $("#btn-sim-pause").textContent = state.sim?.running ? "Pause" : "Resume";
}

function wireWasmControls() {
  $("#btn-sim-launch")?.addEventListener("click", async () => {
    await ensureWasmSim($("#sel-sim-policy").value || "velstand-colab");
    $("#btn-sim-pause").textContent = state.sim?.running ? "Pause" : "Resume";
  });

  $("#sel-sim-policy")?.addEventListener("change", async (ev) => {
    const name = ev.target.value;
    syncActiveSimChip(name);
    if (state.sim?.initialized) {
      await state.sim.selectPolicy(name);
      if (!state.sim.running) state.sim.start();
      $("#btn-sim-pause").textContent = "Pause";
    }
  });

  $("#btn-sim-pause")?.addEventListener("click", () => {
    if (!state.sim?.initialized) return;
    if (state.sim.running) {
      state.sim.pause();
      $("#btn-sim-pause").textContent = "Resume";
    } else {
      state.sim.start();
      $("#btn-sim-pause").textContent = "Pause";
    }
  });

  $("#btn-sim-reset")?.addEventListener("click", () => {
    if (!state.sim?.initialized) return;
    state.sim.resetDuck();
    showToast("MicroDuck reset");
  });

  $("#btn-sim-ball")?.addEventListener("click", () => {
    if (!state.sim?.initialized) return;
    state.sim.placeBall();
    showToast("Soccer ball placed");
  });

  $("#btn-sim-sit")?.addEventListener("click", () => {
    if (!state.sim?.initialized) return;
    state.sim.toggleSitStand();
  });

  $$("[data-twist]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!state.sim?.initialized) return;
      const [vx, vy, vyaw] = btn.dataset.twist.split(",").map(Number);
      state.sim.setDpadTwist(vx, vy, vyaw);
      showToast(`Steer vx=${vx.toFixed(2)} yaw=${vyaw.toFixed(1)}`);
    });
  });

  $("#btn-copy-fleet-push")?.addEventListener("click", () => {
    copyText(
      "HF_TOKEN=hf_... uv run margot publish-fleet --hf-user radfordben --push",
      "Hugging Face fleet push command",
    );
  });

  $$("[data-copy]").forEach((node) => {
    node.addEventListener("click", () => {
      copyText(node.dataset.copy, "command");
    });
  });
}

// ---------------------------------------------------------------------------
// Optional Firebase Auth + Firestore Notes Sync
// ---------------------------------------------------------------------------
async function saveOwnerNote(skillName, favorite, note) {
  if (!state.fb?.user) return;
  const { doc, setDoc, serverTimestamp } = state.fb.fs;
  const ref = doc(state.fb.db, "users", state.fb.user.uid, "skill_notes", skillName);
  await setDoc(ref, { favorite, note, updatedAt: serverTimestamp() }, { merge: true });
  state.fb.notesBySkill.set(skillName, { favorite, note });
  renderSkills();
  showToast(`Saved note for ${skillName}`);
}

async function initOptionalFirebase() {
  let cfg = null;
  try {
    const res = await fetch("./firebase-config.json", { cache: "no-store" });
    if (res.ok) cfg = await res.json();
  } catch {
    return;
  }
  if (!cfg || !cfg.apiKey || !cfg.projectId) return;

  const [appMod, authMod, fsMod] = await Promise.all([
    import("https://www.gstatic.com/firebasejs/11.6.0/firebase-app.js"),
    import("https://www.gstatic.com/firebasejs/11.6.0/firebase-auth.js"),
    import("https://www.gstatic.com/firebasejs/11.6.0/firebase-firestore.js"),
  ]);

  const fbApp = appMod.initializeApp(cfg);
  const auth = authMod.getAuth(fbApp);
  const db = fsMod.getFirestore(fbApp);
  const provider = new authMod.GoogleAuthProvider();
  state.fb = { auth, db, fs: fsMod, user: null, notesBySkill: new Map() };

  const btn = $("#btn-auth");
  const pill = $("#firebase-status");
  btn.hidden = false;
  pill.textContent = "Firebase Ready";

  btn.addEventListener("click", async () => {
    if (state.fb.user) {
      await authMod.signOut(auth);
    } else {
      await authMod.signInWithPopup(auth, provider);
    }
  });

  authMod.onAuthStateChanged(auth, async (user) => {
    state.fb.user = user;
    state.fb.notesBySkill.clear();
    if (user) {
      pill.textContent = user.email || "Signed In";
      btn.textContent = "Sign out";
      const snap = await fsMod.getDocs(fsMod.collection(db, "users", user.uid, "skill_notes"));
      snap.forEach((d) => state.fb.notesBySkill.set(d.id, d.data()));
    } else {
      pill.textContent = "Firebase Ready";
      btn.textContent = "Sign in";
    }
    renderSkills();
  });
}

// ---------------------------------------------------------------------------
// Wire Navigation & Boot
// ---------------------------------------------------------------------------
function wireUI() {
  let savedTheme = "obsidian";
  try {
    savedTheme = localStorage.getItem("margot_portal_theme") || "obsidian";
  } catch {
    savedTheme = "obsidian";
  }
  applyTheme(savedTheme);

  $$("[data-set-theme]").forEach((btn) => {
    btn.addEventListener("click", () => applyTheme(btn.dataset.setTheme));
  });

  $$("[data-nav]").forEach((btn) => {
    btn.addEventListener("click", () => activateView(btn.dataset.nav));
  });

  $$("[data-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.filter = btn.dataset.filter;
      $$("[data-filter]").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-pressed", String(active));
      });
      renderSkills();
    });
  });

  $("#sel-run").addEventListener("change", renderCurve);
  $("#sel-metric").addEventListener("change", renderCurve);
  wireWasmControls();
}

async function boot() {
  wireUI();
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
  if (arenaRes && arenaRes.ok) state.arena = await arenaRes.json();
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
  $("#kpi-rpc").textContent = reh.socket_passed ? `PASS ${reh.socket_checks}/${reh.socket_checks}` : "FAIL";
  $("#nav-count-skills").textContent = String(state.skills.length);
  $("#nav-count-runs").textContent = String(state.runs.length);
  $("#hero-browse-label").textContent = `Browse ${state.skills.length} Skills`;
  $("#ready-onnx-count").textContent = `${reh.passing_bundles}/${reh.total_bundles} READY`;
  $("#ready-rpc-status").textContent = reh.socket_passed ? `PASS ${reh.socket_checks}/${reh.socket_checks}` : "FAIL";

  const runSel = $("#sel-run");
  runSel.replaceChildren(
    ...state.runs.map((r) => el("option", { value: r.id, textContent: `${r.name.toUpperCase()} · ${r.skill}` })),
  );

  renderSkills();
  renderWasmPolicyControls();
  renderCurve();
  renderArena();
  renderFleet();
  await initOptionalFirebase();
}

boot();
