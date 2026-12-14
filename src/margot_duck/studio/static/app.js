// MargotDuck Hub v4.0 — Modular Application Orchestrator

import { $, $$, QuackAudio, apiJson, copyText, el, showToast, syncSliderFill } from "./js/api.js";
import { LearningCurveChart, Oscilloscope } from "./js/charts.js";
import { DriveJoystick } from "./js/joystick.js";
import { CommandPalette } from "./js/palette.js";
import { MicroDuckStage } from "./js/scene3d.js";

const VIEW_TITLES = {
  sim: "Play & Control",
  companion: "Companion Brain",
  policies: "Skill Library",
  training: "Training & Arena",
  hardware: "Hardware & Fleet",
};

const state = {
  view: "sim",
  theme: localStorage.getItem("margot_theme") || "dark",
  paused: false,
  lastQuackSeq: 0,
  catalog: [],
  policyFilter: "all",
  policyQuery: "",
  runs: [],
  selectedRun: null,
  runMetrics: [],
  skills: [],
  emotions: [],
  arena: null,
  fleetPlan: null,
  companion: null,
  lastFrame: null,
  frameCounter: 0,
};

const quack = new QuackAudio();
const scope = new Oscilloscope($("#scope-canvas"));
const curveChart = new LearningCurveChart(
  $("#learning-svg"),
  $("#chart-summary"),
  $("#chart-tooltip"),
);

const stage = new MicroDuckStage($("#viewport-canvas"), $("#viewport-wrap"), {
  onWaypoint: async (x, y) => {
    try {
      const comp = await apiJson("/api/companion/target", {
        method: "POST",
        body: JSON.stringify({ x, y }),
      });
      renderCompanionState(comp);
      showToast(`Walking to (${x}, ${y})`);
    } catch (e) {
      showToast(`Waypoint error: ${e.message}`);
    }
  },
  onRecordChange: (recording) => {
    const btn = $("#btn-record-canvas");
    if (!btn) return;
    btn.textContent = recording ? "Stop Recording" : "Record WebM Clip";
    btn.setAttribute("aria-pressed", String(recording));
    showToast(recording ? "Recording 3D stage..." : "Saved WebM clip");
  },
});

let joystick = null;
let palette = null;

// ---------------------------------------------------------------------------
// Theme Management (Warm Obsidian Studio <-> Ceramic Daylight)
// ---------------------------------------------------------------------------
function applyTheme(theme) {
  state.theme = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = state.theme;
  localStorage.setItem("margot_theme", state.theme);
  const btn = $("#btn-theme-toggle");
  if (btn) btn.textContent = state.theme === "light" ? "Obsidian" : "Daylight";
  stage.applyTheme(state.theme);
  scope.draw();
}

// ---------------------------------------------------------------------------
// Modal Helper (safe DOM nodes)
// ---------------------------------------------------------------------------
function openModal(title, contentNodes) {
  const dlg = $("#modal-dialog");
  $("#modal-title").textContent = title;
  const host = $("#modal-content");
  if (Array.isArray(contentNodes)) host.replaceChildren(...contentNodes);
  else host.replaceChildren(contentNodes);
  if (!dlg.open) dlg.showModal();
}

function verdictBadge(v) {
  const up = String(v || "LOCAL").toUpperCase();
  const cls =
    up === "PASS"
      ? "badge-pass"
      : up === "FAIL"
        ? "badge-fail"
        : up === "BASELINE"
          ? "badge-neutral"
          : "badge-warn";
  return el("span", { className: `badge ${cls}`, textContent: up });
}

// ---------------------------------------------------------------------------
// Workspace Navigation
// ---------------------------------------------------------------------------
function switchView(viewId) {
  if (!VIEW_TITLES[viewId]) return;
  state.view = viewId;
  $$(".nav-btn").forEach((b) => {
    const active = b.dataset.view === viewId;
    b.classList.toggle("active", active);
    if (active) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  });
  $$(".view-panel").forEach((p) => p.classList.toggle("active", p.id === `view-${viewId}`));
  $("#topbar-title").textContent = VIEW_TITLES[viewId];
  document.title = `${VIEW_TITLES[viewId]} | MargotDuck Hub`;
  stage.setActive(viewId === "sim");

  if (viewId === "companion") refreshCompanion();
  if (viewId === "policies") loadPolicyCatalog();
  if (viewId === "training") {
    loadRunsAndSkills();
    loadArenaScores();
  }
  if (viewId === "hardware") {
    loadHardware();
    loadFleetPlan();
  }
}

// ---------------------------------------------------------------------------
// Live 50 Hz WebSocket Telemetry
// ---------------------------------------------------------------------------
function connectWs() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/sim`);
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

function initSensorWidgets() {
  const tofGrid = $("#tof-grid");
  const cells = [];
  for (let i = 0; i < 64; i++) {
    cells.push(el("div", { className: "tof-cell", textContent: "-" }));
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
        const d = Number(frame.tof[r][c]);
        if (d < minD) minD = d;
        const cell = cells[idx++];
        if (!cell) continue;
        const prox = Math.max(0, Math.min(1, 1 - d / 2.5));
        const hue = Math.round(145 - prox * 145);
        cell.style.background = `hsl(${hue}, 58%, ${22 + prox * 24}%)`;
        cell.textContent = d.toFixed(1);
      }
    }
  }
  $("#tof-min-label").textContent = `min ${minD.toFixed(2)} m`;

  const jList = $("#joint-list");
  if (jList.children.length !== 14 && frame.joints) {
    const rows = frame.joints.map((j, i) =>
      el("div", { className: "joint-row" }, [
        el("span", { className: "truncate", textContent: j.name }),
        el("div", { className: "meter-bar" }, [el("div", { className: "meter-fill", id: `jbar-${i}` })]),
        el("span", { id: `jval-${i}`, style: "text-align:end;", textContent: "0.00" }),
      ]),
    );
    jList.replaceChildren(...rows);
  }
  if (frame.joints) {
    const limit = frame.max_torque_limit || 0.65;
    frame.joints.forEach((j, i) => {
      const pct = Math.min(100, (Math.abs(j.torque) / limit) * 100);
      const bar = $(`#jbar-${i}`);
      const val = $(`#jval-${i}`);
      if (bar) {
        bar.style.width = `${pct.toFixed(0)}%`;
        bar.className = `meter-fill ${pct > 82 ? "danger" : pct > 55 ? "" : "ok"}`;
      }
      if (val) val.textContent = `${j.torque >= 0 ? "+" : ""}${j.torque.toFixed(2)}`;
    });
  }
}

function applySimFrame(f) {
  state.frameCounter += 1;
  stage.updateFrame(f);

  const q = f.companion?.quack;
  if (q && q.seq > state.lastQuackSeq) {
    state.lastQuackSeq = q.seq;
    quack.play(q.style);
  }

  scope.push(f.tilt_deg, f.peak_torque_nm, f.lin_vel_body?.[0] || 0);

  if (state.frameCounter % 3 !== 0) return;

  const bundle = f.policy_bundle || f.policy || "stand";
  $("#side-clock").textContent = `${f.sim_time.toFixed(1)}s`;
  $("#side-policy").textContent = bundle;
  $("#side-emotion").textContent = f.s0?.emotion || "neutral";
  $("#stage-policy-label").textContent = bundle;
  $("#stage-mode-badge").textContent = f.policy_mode === "s0_119d_student" ? "S0 119D" : "61D";

  $("#top-tilt").textContent = `${f.tilt_deg.toFixed(1)}°`;
  $("#top-torque").textContent = `${f.peak_torque_nm.toFixed(2)} Nm`;
  $("#top-vx").textContent = `${(f.lin_vel_body?.[0] || 0).toFixed(2)} m/s`;
  $("#top-vin").textContent = `${f.vin_eff.toFixed(2)} V`;

  const fc = f.foot_contacts || [true, true];
  $("#hud-feet-pill").textContent = `L${fc[0] ? "●" : "○"} R${fc[1] ? "●" : "○"}`;
  if (f.mujoco_vis) {
    const grf = Number(f.mujoco_vis.total_grf_n || 0);
    $("#hud-grf-pill").textContent = `${grf.toFixed(1)} N`;
    $("#mj-grf-val").textContent = `${grf.toFixed(2)} N`;
    $("#mj-ncon-val").textContent = String(f.mujoco_vis.ncon || 0);
    if (f.mujoco_vis.com) {
      $("#mj-com-xy").textContent = `${f.mujoco_vis.com[0].toFixed(2)}, ${f.mujoco_vis.com[1].toFixed(2)}`;
      $("#mj-com-z").textContent = `${f.mujoco_vis.com[2].toFixed(3)} m`;
    }
  }
  $("#hud-pos-label").textContent = `z ${f.trunk_z.toFixed(3)} m`;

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

  $$("[data-quick-bundle]").forEach((chip) => {
    chip.classList.toggle("active", chip.dataset.quickBundle === bundle);
  });

  if (f.companion?.vitals) {
    updateVitalsUI(f.companion.vitals, f.companion.active_trick, f.companion.target_xy);
  }

  if (state.view === "sim") {
    scope.draw();
    updateSensors(f);
  }
}

// ---------------------------------------------------------------------------
// Policy Loading & Quick Skill Chips
// ---------------------------------------------------------------------------
async function loadPolicyPath(onnxPath, label = null) {
  try {
    await apiJson("/api/policy/load", {
      method: "POST",
      body: JSON.stringify({ path: onnxPath }),
    });
    const sel = $("#policy-select");
    if (sel) sel.value = onnxPath;
    showToast(`Loaded ${label || onnxPath.split("/").slice(-2).join("/")}`);
  } catch (e) {
    showToast(`Load error: ${e.message}`);
  }
}

async function loadEmotions() {
  state.emotions = await apiJson("/api/s0/emotions");
  const grid = $("#emotion-grid");
  const btns = state.emotions.map((e) =>
    el("button", {
      type: "button",
      className: `emo-btn${e.name === "neutral" ? " active" : ""}`,
      "data-emo": e.name,
      "aria-pressed": String(e.name === "neutral"),
      textContent: e.name,
      onclick: async () => {
        try {
          await apiJson("/api/s0/emotion", {
            method: "POST",
            body: JSON.stringify({ emotion: e.name }),
          });
          showToast(`Emotion: ${e.name}`);
        } catch (err) {
          showToast(err.message);
        }
      },
    }),
  );
  grid.replaceChildren(...btns);
}

// ---------------------------------------------------------------------------
// Companion Workspace
// ---------------------------------------------------------------------------
function updateVitalsUI(v, activeTrick, targetXy) {
  const setBar = (id, val) => {
    const pct = Math.round((val || 0) * 100);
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
    btnAuto.textContent = v.autonomous_enabled ? "Disable Auto" : "Enable Auto";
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
    chatBox.replaceChildren(
      el("div", {
        className: "hint",
        textContent: "Say hello or click a quick prompt above. Margot responds with S0 emotions, walks, and tricks.",
      }),
    );
  } else {
    const msgs = [];
    for (const m of comp.chat) {
      if (m.user) {
        msgs.push(
          el("div", { className: "chat-msg user" }, [
            el("div", { className: "chat-bubble", textContent: m.user }),
            el("div", { className: "chat-meta", textContent: m.source || "chat" }),
          ]),
        );
      }
      if (m.duck) {
        const tags = [m.emotion && `emo:${m.emotion}`, m.trick && `trick:${m.trick}`].filter(Boolean).join(" · ");
        msgs.push(
          el("div", { className: "chat-msg duck" }, [
            el("div", { className: "chat-bubble", textContent: m.duck }),
            el("div", { className: "chat-meta", textContent: `Margot${tags ? ` · ${tags}` : ""}` }),
          ]),
        );
      }
    }
    chatBox.replaceChildren(...msgs);
    chatBox.scrollTop = chatBox.scrollHeight;
  }

  const feed = $("#comp-decision-feed");
  if (!comp.decisions || comp.decisions.length === 0) {
    feed.replaceChildren(el("div", { className: "hint", textContent: "No autonomous decisions logged yet." }));
  } else {
    const items = comp.decisions.map((d) =>
      el("div", { className: "decision-item" }, [
        el("div", {}, [
          el("strong", { textContent: d.goal }),
          " ",
          el("span", { className: "badge badge-neutral", textContent: d.source }),
          el("div", { className: "hint", style: "margin-block-start:2px;", textContent: d.reason || "" }),
        ]),
        el("div", {
          className: "mono",
          style: "text-align:end;font-size:11px;color:var(--accent);white-space:nowrap;",
          textContent: [d.emotion && `emo=${d.emotion}`, d.trick && `trick=${d.trick}`].filter(Boolean).join("\n"),
        }),
      ]),
    );
    feed.replaceChildren(...items);
  }
}

async function refreshCompanion() {
  renderCompanionState(await apiJson("/api/companion/state"));
}

async function sendCompanionChat(message, source = "chat") {
  if (!message.trim()) return;
  try {
    const res = await apiJson("/api/companion/chat", {
      method: "POST",
      body: JSON.stringify({ message, source }),
    });
    renderCompanionState(res.state);
    if (res.directive?.quack) quack.play(res.directive.quack);
  } catch (e) {
    showToast(`Companion error: ${e.message}`);
  }
}

// ---------------------------------------------------------------------------
// Skill Library Workspace
// ---------------------------------------------------------------------------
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

async function loadPolicyCatalog() {
  state.catalog = await apiJson("/api/policies/catalog");
  $("#badge-policies").textContent = String(state.catalog.length);

  const opts = state.catalog.map((p) =>
    el("option", {
      value: p.onnx_path,
      textContent: `[${p.group}] ${p.name} (${p.obs_dim}D -> ${p.action_dim}D)`,
    }),
  );
  $("#policy-select").replaceChildren(...opts);
  $("#hw-policy").replaceChildren(...opts.map((o) => o.cloneNode(true)));

  // Populate One-Click Skill Swap chips in Play & Control dock
  const passingCustom = state.catalog.filter(
    (p) => p.group === "custom" && p.eval?.verdict === "PASS" && p.slot !== "tof_nav",
  );
  const chipNodes = passingCustom.map((p) =>
    el("button", {
      type: "button",
      className: "chip-btn",
      "data-quick-bundle": p.name,
      textContent: p.name.replace(/-colab$/, ""),
      onclick: () => loadPolicyPath(p.onnx_path, p.name),
    }),
  );
  $("#quick-skill-chips").replaceChildren(...chipNodes);

  renderPolicyCatalog();
}

function renderPolicyCatalog() {
  const q = state.policyQuery.trim().toLowerCase();
  const filtered = state.catalog.filter((p) => {
    const matchGroup = state.policyFilter === "all" || p.group === state.policyFilter;
    const matchQuery = !q || `${p.name} ${p.description} ${p.slot}`.toLowerCase().includes(q);
    return matchGroup && matchQuery;
  });

  const grid = $("#policy-grid");
  const cards = filtered.map((p) => {
    const ev = p.eval || {};
    const survStr =
      ev.type === "s0"
        ? `${ev.standing_pass} / ${ev.walking_pass}`
        : ev.survival_rate != null
          ? `${Math.round(ev.survival_rate * 100)}%`
          : "-";
    const tauVal = ev.max_torque_nm ?? ev.peak_torque_nm;
    const azVal = ev.max_impact_az ?? ev.peak_impact_az;

    const mediaWrap = el("div", { className: "policy-media" });
    if (p.preview_mp4) {
      const vid = el("video", {
        muted: "",
        loop: "",
        playsinline: "",
        preload: "none",
        "data-src": p.preview_mp4,
        "aria-label": `${p.name} simulation preview`,
      });
      vid.muted = true;
      vid.loop = true;
      vid.playsInline = true;
      mediaWrap.appendChild(vid);
      videoObserver.observe(vid);
    } else if (p.contact_sheet) {
      mediaWrap.appendChild(
        el("img", { src: p.contact_sheet, loading: "lazy", alt: `${p.name} contact sheet` }),
      );
    } else {
      mediaWrap.appendChild(
        el("div", {
          className: "policy-media-placeholder",
          textContent: `${p.obs_dim}D -> ${p.action_dim}D · ${p.size_kb} KB`,
        }),
      );
    }

    return el("article", { className: "policy-card" }, [
      mediaWrap,
      el("div", { className: "policy-body" }, [
        el("div", { className: "policy-title-row" }, [
          el("h4", { className: "policy-title", textContent: p.name }),
          verdictBadge(ev.verdict),
        ]),
        el("p", { className: "policy-desc", textContent: p.description || "" }),
        el("div", { className: "policy-metrics" }, [
          el("div", { className: "policy-metric" }, [
            el("span", { textContent: "Survival" }),
            el("strong", { textContent: survStr }),
          ]),
          el("div", { className: "policy-metric" }, [
            el("span", { textContent: "Peak τ" }),
            el("strong", { textContent: tauVal != null ? `${Number(tauVal).toFixed(2)} Nm` : "-" }),
          ]),
          el("div", { className: "policy-metric" }, [
            el("span", { textContent: "Impact |az|" }),
            el("strong", { textContent: azVal != null ? `${Number(azVal).toFixed(1)}` : "-" }),
          ]),
        ]),
        el("div", { className: "policy-actions" }, [
          el("button", {
            type: "button",
            className: "btn btn-primary btn-xs",
            textContent: "Load in 3D",
            onclick: async () => {
              await loadPolicyPath(p.onnx_path, p.name);
              switchView("sim");
            },
          }),
          el("button", {
            type: "button",
            className: "btn btn-xs",
            textContent: "Inspect",
            onclick: () => openPolicyInspector(p),
          }),
          el("button", {
            type: "button",
            className: "btn btn-xs",
            textContent: "Copy Deploy",
            onclick: () => copyText(p.deploy_cmd, `${p.name} deploy command`),
          }),
        ]),
      ]),
    ]);
  });
  grid.replaceChildren(...cards);

  const tbody = $("#policy-compare-table tbody");
  const customs = state.catalog.filter((p) => p.group === "custom");
  const rows = customs.map((p) => {
    const ev = p.eval || {};
    const surv =
      ev.type === "s0"
        ? `S ${ev.standing_pass} / W ${ev.walking_pass}`
        : ev.survival_rate != null
          ? `${Math.round(ev.survival_rate * 100)}%`
          : "-";
    const tau = ev.max_torque_nm ?? ev.peak_torque_nm;
    const az = ev.max_impact_az ?? ev.peak_impact_az;
    const rmse =
      ev.mean_leg_rmse_rad != null
        ? `leg ${ev.mean_leg_rmse_rad}`
        : ev.mean_vel_rmse != null
          ? `vel ${ev.mean_vel_rmse}`
          : "-";
    return el("tr", {}, [
      el("td", { className: "mono", textContent: p.name }),
      el("td", { className: "mono", textContent: `${p.obs_dim}D -> ${p.action_dim}D` }),
      el("td", {}, [verdictBadge(ev.verdict)]),
      el("td", { textContent: surv }),
      el("td", { className: "mono", textContent: tau != null ? `${tau} Nm` : "-" }),
      el("td", { className: "mono", textContent: az != null ? `${az} m/s²` : "-" }),
      el("td", { className: "mono", textContent: rmse }),
      el("td", { className: "mono", textContent: `${p.size_kb} KB` }),
    ]);
  });
  tbody.replaceChildren(...rows);
}

function openPolicyInspector(p) {
  const nodes = [
    el("p", { className: "hint", style: "margin:0;", textContent: p.description || "" }),
    el("div", { className: "meta-grid-2" }, [
      el("div", { className: "meta-cell" }, [el("span", { textContent: "Contract" }), el("strong", { textContent: `${p.obs_dim}D -> ${p.action_dim}D (${p.slot})` })]),
      el("div", { className: "meta-cell" }, [el("span", { textContent: "Bundle Size" }), el("strong", { textContent: `${p.size_kb} KB` })]),
    ]),
  ];
  if (p.contact_sheet) {
    nodes.push(
      el("img", {
        src: p.contact_sheet,
        alt: `${p.name} contact sheet`,
        style: "inline-size:100%;border-radius:10px;border:1px solid var(--border);display:block;",
      }),
    );
  }
  const scenarios = p.eval?.scenarios || [];
  if (scenarios.length) {
    nodes.push(
      el("div", { className: "table-wrap" }, [
        el("table", { className: "data-table" }, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", { textContent: "BAM M6 Scenario" }),
              el("th", { textContent: "Status" }),
              el("th", { textContent: "Peak τ" }),
              el("th", { textContent: "Peak |az|" }),
            ]),
          ]),
          el(
            "tbody",
            {},
            scenarios.map((sc) =>
              el("tr", {}, [
                el("td", { textContent: sc.name }),
                el("td", {}, [verdictBadge(sc.survived ? "PASS" : "FAIL")]),
                el("td", { className: "mono", textContent: `${Number(sc.peak_torque_nm || 0).toFixed(2)} Nm` }),
                el("td", { className: "mono", textContent: `${Number(sc.peak_impact_az || 0).toFixed(1)} m/s²` }),
              ]),
            ),
          ),
        ]),
      ]),
    );
  }
  nodes.push(el("pre", { className: "code-block" }, [el("code", { textContent: p.deploy_cmd })]));
  const actionRow = el("div", { style: "display:flex;gap:8px;flex-wrap:wrap;" }, [
    el("button", {
      type: "button",
      className: "btn btn-primary btn-sm",
      textContent: "Load into Live 3D",
      onclick: async () => {
        $("#modal-dialog").close();
        await loadPolicyPath(p.onnx_path, p.name);
        switchView("sim");
      },
    }),
    !p.is_s0
      ? el("button", {
          type: "button",
          className: "btn btn-sm",
          textContent: "Run Live BAM M6 Eval",
          onclick: () => runLiveBamEval(p.onnx_path, p.name),
        })
      : null,
  ]);
  nodes.push(actionRow);
  openModal(`${p.name} Inspector`, nodes);
}

async function runLiveBamEval(onnxPath, name) {
  showToast(`Running BAM M6 eval on ${name}...`);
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
        openModal(`BAM M6 Eval · ${name}`, [
          el("div", { style: "display:flex;gap:8px;align-items:center;" }, [
            verdictBadge(rep.verdict),
            el("span", { className: "mono hint", textContent: `suite=${rep.suite}` }),
          ]),
          el("pre", { className: "code-block" }, [el("code", { textContent: JSON.stringify(rep.safety_gates, null, 2) })]),
        ]);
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
// Training & Official Arena Workspace
// ---------------------------------------------------------------------------
async function loadArenaScores() {
  const data = await apiJson("/api/arena/scores");
  state.arena = data;
  const tbody = $("#arena-table tbody");
  const results = data.results || [];
  if (data.scorer) {
    $("#arena-meta").textContent = `${data.scorer} · ${data.platform || "MuJoCo 3.10"}`;
  }
  if (!results.length) {
    tbody.replaceChildren(
      el("tr", {}, [el("td", { colspan: "5", className: "hint", textContent: "No Arena benchmarks recorded yet." })]),
    );
    return;
  }
  const rows = results.map((r) => {
    const fin = Number(r.seeds_finished ?? 0);
    const cls = fin === 5 ? "badge-pass" : fin > 0 ? "badge-warn" : "badge-fail";
    const timeStr = fin > 0 && r.score != null ? `${Number(r.score).toFixed(3)} s` : "DNF";
    const vxStr = r.command_vx != null ? `${Number(r.command_vx).toFixed(2)} m/s` : "-";
    return el("tr", {}, [
      el("td", { className: "mono", textContent: r.bundle }),
      el("td", { textContent: r.event || r.event_id || "-" }),
      el("td", {}, [el("span", { className: `badge ${cls}`, textContent: `${fin}/5` })]),
      el("td", { className: "mono", textContent: timeStr }),
      el("td", { className: "mono", textContent: vxStr }),
    ]);
  });
  tbody.replaceChildren(...rows);
}

async function loadRunsAndSkills() {
  const [runs, skills] = await Promise.all([apiJson("/api/runs/all"), apiJson("/api/skills")]);
  state.runs = runs;
  state.skills = skills;
  $("#badge-runs").textContent = String(runs.length);

  $("#tr-skill").replaceChildren(
    ...skills.map((s) => el("option", { value: s.name, textContent: `${s.name} — ${s.title}` })),
  );
  updateTrainCommand();
  renderRunsTable();

  const withMetrics = runs.find((r) => r.has_metrics);
  if (withMetrics && !state.selectedRun) selectRun(withMetrics.run_name);
}

function renderRunsTable() {
  const tbody = $("#runs-table tbody");
  const rows = state.runs.map((r) => {
    const stepsStr = r.total_steps ? `${(r.total_steps / 1e6).toFixed(2)}M` : "-";
    const rewStr = r.ep_rew_mean != null ? Number(r.ep_rew_mean).toFixed(2) : "-";
    const stdBc =
      r.bc_loss != null
        ? `bc ${Number(r.bc_loss).toFixed(4)}`
        : r.policy_std != null
          ? `σ ${Number(r.policy_std).toFixed(3)}`
          : "-";
    const spsStr = r.steps_per_sec ? Math.round(r.steps_per_sec).toLocaleString() : "-";
    const sel = state.selectedRun === r.run_name;
    return el(
      "tr",
      {
        className: sel ? "selected" : "",
        tabindex: "0",
        "aria-selected": String(sel),
        style: "cursor:pointer;",
        onclick: () => selectRun(r.run_name),
        onkeydown: (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            selectRun(r.run_name);
          }
        },
      },
      [
        el("td", { className: "mono" }, [
          r.run_name,
          " ",
          r.has_metrics ? el("span", { className: "badge badge-pass", textContent: "curve" }) : null,
        ]),
        el("td", { textContent: r.task || "-" }),
        el("td", { textContent: String(r.gpu || "").split(",")[0] || "-" }),
        el("td", { className: "mono", textContent: stepsStr }),
        el("td", { className: "mono", textContent: rewStr }),
        el("td", { className: "mono", textContent: stdBc }),
        el("td", { className: "mono", textContent: spsStr }),
      ],
    );
  });
  tbody.replaceChildren(...rows);
}

async function selectRun(runName) {
  state.selectedRun = runName;
  renderRunsTable();
  $("#chart-title").textContent = `Learning Curve · ${runName}`;
  state.runMetrics = await apiJson(`/api/runs/${encodeURIComponent(runName)}/metrics`);
  curveChart.render(runName, state.runMetrics, $("#chart-metric-select").value);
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
      $("#tr-skill-meta").textContent = `${sk.manifest_kind} · symmetry=${sk.use_symmetry ? "ON" : "OFF"} · ${Object.keys(sk.reward_weights).length} terms`;
    }
  } catch {
    // ignore transient error
  }
}

// ---------------------------------------------------------------------------
// Hardware & Fleet Workspace
// ---------------------------------------------------------------------------
async function loadHardware() {
  const hw = await apiJson("/api/hardware/status");
  $("#badge-hw").textContent = hw.robotd_socket.connected
    ? "Robot"
    : hw.duck_sim_socket.connected
      ? "duck-sim"
      : "Ready";

  $("#hw-kpis").replaceChildren(
    el("div", { className: "kpi-card" }, [
      el("span", { className: "kpi-label", textContent: "MicroDuck robotd" }),
      el("strong", {
        className: "kpi-value",
        style: `color:${hw.robotd_socket.connected ? "var(--ok)" : "var(--text-muted)"};`,
        textContent: hw.robotd_socket.connected ? "Connected" : "Offline",
      }),
      el("span", { className: "kpi-sub mono", textContent: hw.robotd_socket.path }),
    ]),
    el("div", { className: "kpi-card" }, [
      el("span", { className: "kpi-label", textContent: "Official duck-sim" }),
      el("strong", {
        className: "kpi-value",
        style: `color:${hw.duck_sim_socket.connected ? "var(--ok)" : "var(--text-muted)"};`,
        textContent: hw.duck_sim_socket.connected ? "Connected" : "Idle",
      }),
      el("span", { className: "kpi-sub mono", textContent: hw.duck_sim_socket.path }),
    ]),
    el("div", { className: "kpi-card" }, [
      el("span", { className: "kpi-label", textContent: "Custom Bundles" }),
      el("strong", { className: "kpi-value", textContent: String(hw.custom_bundles_ready) }),
      el("span", {
        className: "kpi-sub",
        textContent: `S0 Student: ${hw.s0_ready ? "Ready" : "Missing"} · Refs: ${hw.s0_refs_present ? "84 takes" : "Missing"}`,
      }),
    ]),
  );
}

async function loadFleetPlan(refresh = false) {
  const hfUser = $("#hw-hf-user")?.value.trim() || "radfordben";
  const q = refresh ? "&refresh=true" : "";
  const plan = await apiJson(`/api/fleet/plan?hf_user=${encodeURIComponent(hfUser)}${q}`);
  state.fleetPlan = plan;
  $("#hf-fleet-cmd").textContent = plan.push_command;

  const tbody = $("#fleet-plan-table tbody");
  const rows = (plan.bundles || []).map((b) => {
    const issueText = Array.isArray(b.issues) && b.issues.length ? b.issues.join("; ") : "";
    return el("tr", {}, [
      el("td", { className: "mono", textContent: b.name || b.bundle || "-" }),
      el("td", { className: "mono", textContent: b.repo_id }),
      el("td", { className: "mono", textContent: `${b.kind} / ${b.encoding}` }),
      el("td", {}, [
        el("span", {
          className: `badge ${b.ready ? "badge-pass" : "badge-fail"}`,
          textContent: b.ready ? "READY" : "SKIPPED",
        }),
        issueText ? " " : null,
        issueText ? el("span", { className: "hint", textContent: issueText }) : null,
      ]),
    ]);
  });
  tbody.replaceChildren(...rows);
}

// ---------------------------------------------------------------------------
// Native MuJoCo Inspector & Rollout MP4 Modal
// ---------------------------------------------------------------------------
function openMujocoSnapModal() {
  const flags = [
    ["contacts", "Contact Points", stage.vis.contacts],
    ["forces", "Contact Forces", stage.vis.contacts],
    ["com", "Center of Mass", stage.vis.com],
    ["joints", "Joint Axes", stage.vis.axes],
    ["inertia", "Inertia Ellipsoids", false],
    ["convexhull", "Convex Hulls", false],
    ["collisions", "Collision Geoms", stage.vis.collisions],
    ["transparent", "Transparent Skin", stage.vis.xray],
    ["wireframe", "Wireframe", stage.vis.wireframe],
  ];

  const img = el("img", {
    alt: "Native MuJoCo render",
    style: "inline-size:100%;max-block-size:440px;object-fit:contain;display:block;border-radius:10px;background:#0d0f12;",
  });
  const status = el("span", { className: "mono hint", textContent: "Rendering native MuJoCo frame..." });
  const az = el("input", { type: "range", min: "0", max: "360", value: "135" });
  const elv = el("input", { type: "range", min: "-75", max: "15", value: "-18" });
  const dist = el("input", { type: "range", min: "0.35", max: "1.6", step: "0.05", value: "0.68" });

  const checks = flags.map(([key, label, checked]) => {
    const inp = el("input", { type: "checkbox", "data-mjs": key });
    inp.checked = Boolean(checked);
    return el("label", { style: "display:flex;gap:6px;align-items:center;font-size:12px;" }, [inp, label]);
  });

  const refresh = () => {
    const qs = new URLSearchParams();
    checks.forEach((lbl) => {
      const inp = lbl.querySelector("input");
      qs.set(inp.dataset.mjs, inp.checked ? "true" : "false");
    });
    qs.set("azimuth", az.value);
    qs.set("elevation", elv.value);
    qs.set("distance", dist.value);
    qs.set("t", String(Date.now()));
    status.textContent = "Rendering...";
    img.onload = () => {
      status.textContent = `Rendered (az=${az.value}°, el=${elv.value}°, d=${dist.value}m)`;
    };
    img.src = `/api/sim/mujoco_frame.jpg?${qs.toString()}`;
  };

  checks.forEach((lbl) => lbl.querySelector("input").addEventListener("change", refresh));
  [az, elv, dist].forEach((r) => {
    syncSliderFill(r);
    r.addEventListener("input", () => syncSliderFill(r));
    r.addEventListener("change", refresh);
  });

  openModal("Native MuJoCo Renderer", [
    img,
    el("div", { className: "btn-grid-3" }, checks),
    el("div", { className: "btn-grid-3" }, [
      el("label", { className: "field" }, [el("span", { className: "kpi-label", textContent: "Azimuth" }), az]),
      el("label", { className: "field" }, [el("span", { className: "kpi-label", textContent: "Elevation" }), elv]),
      el("label", { className: "field" }, [el("span", { className: "kpi-label", textContent: "Distance" }), dist]),
    ]),
    el("div", { style: "display:flex;gap:10px;align-items:center;" }, [
      el("button", { type: "button", className: "btn btn-primary btn-sm", textContent: "Refresh Frame", onclick: refresh }),
      status,
    ]),
  ]);
  refresh();
}

async function triggerRenderMp4() {
  showToast("Rendering 4s MuJoCo MP4 and contact sheet...");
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
        const vid = el("video", {
          src: st.video_url,
          controls: "",
          loop: "",
          muted: "",
          playsinline: "",
          style: "inline-size:100%;border-radius:10px;border:1px solid var(--border);",
        });
        const img = el("img", {
          src: st.sheet_url,
          alt: "3x3 rollout contact sheet",
          style: "inline-size:100%;border-radius:10px;border:1px solid var(--border);",
        });
        openModal("MuJoCo Rollout MP4 & Contact Sheet", [vid, img]);
      } else if (st.status === "failed") {
        clearInterval(poll);
        showToast(`Render failed: ${st.error}`);
      }
    }, 1800);
  } catch (e) {
    showToast(`Render error: ${e.message}`);
  }
}

// ---------------------------------------------------------------------------
// Command Palette Actions
// ---------------------------------------------------------------------------
function buildPaletteActions() {
  const actions = [
    { label: "Workspace: Play & Control", category: "Navigate", run: () => switchView("sim") },
    { label: "Workspace: Companion Brain", category: "Navigate", run: () => switchView("companion") },
    { label: "Workspace: Skill Library", category: "Navigate", run: () => switchView("policies") },
    { label: "Workspace: Training & Arena", category: "Navigate", run: () => switchView("training") },
    { label: "Workspace: Hardware & Fleet", category: "Navigate", run: () => switchView("hardware") },
    {
      label: `Switch Theme to ${state.theme === "light" ? "Obsidian Dark" : "Ceramic Daylight"}`,
      category: "Theme",
      run: () => applyTheme(state.theme === "light" ? "dark" : "light"),
    },
    {
      label: "Reset Duck to Standing",
      category: "Sim",
      run: () => $("#btn-quick-reset").click(),
    },
    {
      label: "Play Happy Pollen Quack",
      category: "Voice",
      run: () => quack.play("happy"),
    },
    {
      label: "Spawn Face Down (Test Recovery)",
      category: "Sim",
      run: () => $('[data-spawn="face_down"]').click(),
    },
  ];

  for (const p of state.catalog.filter((c) => c.group === "custom")) {
    actions.push({
      label: `Load Skill: ${p.name}`,
      category: `Policy · ${p.eval?.verdict || ""}`,
      keywords: p.description,
      run: async () => {
        await loadPolicyPath(p.onnx_path, p.name);
        switchView("sim");
      },
    });
  }
  for (const e of state.emotions) {
    actions.push({
      label: `Trigger S0 Emotion: ${e.name}`,
      category: "Emotion",
      run: async () => {
        await apiJson("/api/s0/emotion", { method: "POST", body: JSON.stringify({ emotion: e.name }) });
        showToast(`Emotion: ${e.name}`);
      },
    });
  }
  return actions;
}

// ---------------------------------------------------------------------------
// UI Wiring
// ---------------------------------------------------------------------------
function wireUI() {
  applyTheme(state.theme);

  $("#btn-theme-toggle").addEventListener("click", () =>
    applyTheme(state.theme === "light" ? "dark" : "light"),
  );

  palette = new CommandPalette(
    $("#palette-dialog"),
    $("#palette-input"),
    $("#palette-list"),
    buildPaletteActions,
  );
  $("#btn-open-palette").addEventListener("click", () => palette.open());
  $("#btn-stage-policy").addEventListener("click", () => palette.open());

  // Navigation rail
  $$(".nav-btn").forEach((btn) => btn.addEventListener("click", () => switchView(btn.dataset.view)));

  // Dock tabs with arrow-key support
  const dockTabs = $$(".dock-tab");
  const activateDock = (tab, moveFocus = false) => {
    dockTabs.forEach((t) => {
      const sel = t === tab;
      t.classList.toggle("active", sel);
      t.setAttribute("aria-selected", String(sel));
      t.tabIndex = sel ? 0 : -1;
    });
    $$(".dock-pane").forEach((p) => {
      const active = p.id === `dock-${tab.dataset.dock}`;
      p.classList.toggle("active", active);
      p.hidden = !active;
    });
    if (moveFocus) tab.focus();
  };
  dockTabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activateDock(tab));
    tab.addEventListener("keydown", (ev) => {
      let next = null;
      if (ev.key === "ArrowRight") next = (idx + 1) % dockTabs.length;
      else if (ev.key === "ArrowLeft") next = (idx - 1 + dockTabs.length) % dockTabs.length;
      if (next !== null) {
        ev.preventDefault();
        activateDock(dockTabs[next], true);
      }
    });
  });

  // Camera presets
  $$("[data-cam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      stage.camMode = btn.dataset.cam;
      $$("[data-cam]").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-pressed", String(active));
      });
    });
  });

  // MuJoCo overlay switches in Layers popover
  $$("[data-vis]").forEach((chk) => {
    chk.addEventListener("change", () => stage.setVis(chk.dataset.vis, chk.checked));
  });
  $("#btn-clear-trail").addEventListener("click", () => {
    stage.clearTrail();
    showToast("Cleared path trail");
  });

  // Capture & Render popover actions
  $("#btn-mujoco-snap").addEventListener("click", openMujocoSnapModal);
  $("#btn-dock-mujoco-snap").addEventListener("click", openMujocoSnapModal);
  $("#btn-render-mp4").addEventListener("click", triggerRenderMp4);
  $("#btn-dock-render-mp4").addEventListener("click", triggerRenderMp4);
  $("#btn-record-canvas").addEventListener("click", () => {
    try {
      stage.toggleRecording();
    } catch (e) {
      showToast(`Recording unavailable: ${e.message}`);
    }
  });

  // Oscilloscope toggle
  $("#btn-toggle-scope").addEventListener("click", (ev) => {
    const body = $("#scope-body");
    const open = body.hidden;
    body.hidden = !open;
    ev.target.textContent = open ? "Hide 50 Hz Oscilloscope" : "Show 50 Hz Oscilloscope";
    ev.target.setAttribute("aria-expanded", String(open));
    if (open) scope.draw();
    setTimeout(() => stage.resize(), 20);
  });

  // Stage quick controls
  $("#btn-pause-sim").addEventListener("click", async (ev) => {
    state.paused = !state.paused;
    await apiJson("/api/sim/pause", { method: "POST", body: JSON.stringify({ paused: state.paused }) });
    ev.target.textContent = state.paused ? "Resume" : "Pause";
    ev.target.setAttribute("aria-pressed", String(state.paused));
  });

  $("#btn-step-sim").addEventListener("click", async () => {
    state.paused = true;
    $("#btn-pause-sim").textContent = "Resume";
    $("#btn-pause-sim").setAttribute("aria-pressed", "true");
    await apiJson("/api/sim/step", { method: "POST" });
  });

  $("#btn-stage-shove").addEventListener("click", () =>
    apiJson("/api/push", { method: "POST", body: JSON.stringify({ dvx: 0.1, dvy: 0.28 }) }),
  );
  $("#btn-stage-quack").addEventListener("click", () => quack.play("playful"));

  $("#btn-waypoint-mode").addEventListener("click", (ev) => {
    stage.waypointMode = !stage.waypointMode;
    ev.target.classList.toggle("btn-primary", stage.waypointMode);
    ev.target.classList.toggle("btn-ghost", !stage.waypointMode);
    ev.target.setAttribute("aria-pressed", String(stage.waypointMode));
    showToast(stage.waypointMode ? "Click anywhere on the 3D floor to walk there" : "Click-to-Walk off");
  });

  // Topbar speed / voice / reset
  $("#sel-sim-speed").addEventListener("change", async (ev) => {
    const speed = parseFloat(ev.target.value) || 1.0;
    await apiJson("/api/sim/speed", { method: "POST", body: JSON.stringify({ speed }) });
    showToast(`Speed: ${speed}x`);
  });

  $("#btn-audio-toggle").addEventListener("click", (ev) => {
    quack.enabled = !quack.enabled;
    ev.target.textContent = `Voice: ${quack.enabled ? "On" : "Off"}`;
    ev.target.setAttribute("aria-pressed", String(quack.enabled));
    if (quack.enabled) quack.play("happy");
  });

  $("#btn-quick-reset").addEventListener("click", async () => {
    stage.clearTrail();
    await apiJson("/api/reset", { method: "POST", body: JSON.stringify({ spawn_mode: "standing" }) });
    showToast("Reset to standing pose");
  });

  // Tactile 2D Drive Joystick + Sliders
  const pushTwist = async (vx, vy, vyaw) => {
    $("#sl-vx").value = vx;
    $("#sl-vy").value = vy;
    $("#sl-vyaw").value = vyaw;
    $("#out-vx").textContent = Number(vx).toFixed(2);
    $("#out-vy").textContent = Number(vy).toFixed(2);
    $("#out-vyaw").textContent = Number(vyaw).toFixed(2);
    $("#joy-readout").textContent = `vx ${Number(vx).toFixed(2)} · yaw ${Number(vyaw).toFixed(2)}`;
    ["#sl-vx", "#sl-vy", "#sl-vyaw"].forEach((s) => syncSliderFill($(s)));
    joystick?.setVisual(vx, vyaw);
    await apiJson("/api/command", {
      method: "POST",
      body: JSON.stringify({ vx: Number(vx), vy: Number(vy), vyaw: Number(vyaw) }),
    });
  };

  joystick = new DriveJoystick($("#drive-joystick"), $("#drive-knob"), {
    maxVx: 0.4,
    maxVyaw: 1.0,
    onChange: (vx, vyaw) => pushTwist(vx, parseFloat($("#sl-vy").value) || 0, vyaw),
  });

  ["#sl-vx", "#sl-vy", "#sl-vyaw"].forEach((sel) => {
    const inp = $(sel);
    syncSliderFill(inp);
    inp.addEventListener("input", () =>
      pushTwist(
        parseFloat($("#sl-vx").value),
        parseFloat($("#sl-vy").value),
        parseFloat($("#sl-vyaw").value),
      ),
    );
  });
  $("#btn-zero-twist").addEventListener("click", () => pushTwist(0, 0, 0));

  // Keyboard shortcuts (1-5 workspaces, WASD + Space teleop)
  const navOrder = ["sim", "companion", "policies", "training", "hardware"];
  window.addEventListener("keydown", (ev) => {
    if ($("#modal-dialog")?.open || $("#palette-dialog")?.open) return;
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
    if (!ev.metaKey && !ev.ctrlKey && !ev.altKey && ["1", "2", "3", "4", "5"].includes(ev.key)) {
      switchView(navOrder[Number(ev.key) - 1]);
      return;
    }
    const k = ev.key.toLowerCase();
    if (k === "w") pushTwist(0.28, 0, 0);
    else if (k === "s") pushTwist(-0.22, 0, 0);
    else if (k === "a") pushTwist(parseFloat($("#sl-vx").value) || 0, 0, 0.7);
    else if (k === "d") pushTwist(parseFloat($("#sl-vx").value) || 0, 0, -0.7);
    else if (k === " ") {
      ev.preventDefault();
      pushTwist(0, 0, 0);
    }
  });

  // Policy load dropdown & refresh
  $("#btn-load-policy").addEventListener("click", () => {
    const p = $("#policy-select").value;
    if (p) loadPolicyPath(p);
  });
  $("#btn-refresh-policies").addEventListener("click", loadPolicyCatalog);

  // Forced spawns & shoves
  $("#btn-push-side").addEventListener("click", () =>
    apiJson("/api/push", { method: "POST", body: JSON.stringify({ dvx: 0.08, dvy: 0.25 }) }),
  );
  $("#btn-push-hard").addEventListener("click", () =>
    apiJson("/api/push", { method: "POST", body: JSON.stringify({ dvx: 0.22, dvy: 0.4 }) }),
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

  // Backlash & LiPo voltage
  syncSliderFill($("#sl-vin"));
  $("#chk-backlash").addEventListener("change", () =>
    apiJson("/api/reset", {
      method: "POST",
      body: JSON.stringify({ spawn_mode: "standing", backlash: $("#chk-backlash").checked }),
    }),
  );
  $("#sl-vin").addEventListener("input", (ev) => {
    syncSliderFill(ev.target);
    $("#out-vin").textContent = `${parseFloat(ev.target.value).toFixed(1)}V`;
  });
  $("#sl-vin").addEventListener("change", (ev) => {
    apiJson("/api/reset", {
      method: "POST",
      body: JSON.stringify({ spawn_mode: "standing", vin: parseFloat(ev.target.value) }),
    });
  });

  // Companion interactions & soundboard
  $("#btn-comp-auto").addEventListener("click", async () => {
    const cur = Boolean(state.companion?.vitals?.autonomous_enabled);
    const comp = await apiJson("/api/companion/toggle", {
      method: "POST",
      body: JSON.stringify({ enabled: !cur }),
    });
    renderCompanionState(comp);
    showToast(!cur ? "Autonomous companion active" : "Manual mode");
  });

  $$("[data-interact]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const res = await apiJson("/api/companion/interact", {
        method: "POST",
        body: JSON.stringify({ kind: btn.dataset.interact }),
      });
      renderCompanionState(res.state);
      if (res.directive?.quack) quack.play(res.directive.quack);
    });
  });

  $$("[data-quack]").forEach((btn) => {
    btn.addEventListener("click", () => {
      quack.play(btn.dataset.quack);
      showToast(`Pollen voice: ${btn.dataset.quack}`);
    });
  });

  $("#btn-target-ahead").addEventListener("click", async () => {
    renderCompanionState(
      await apiJson("/api/companion/target", { method: "POST", body: JSON.stringify({ x: 1.2, y: 0.0 }) }),
    );
    showToast("Margot walking to (1.2, 0.0)");
  });
  $("#btn-target-clear").addEventListener("click", async () => {
    renderCompanionState(
      await apiJson("/api/companion/target", { method: "POST", body: JSON.stringify({ x: null, y: null }) }),
    );
  });

  const chatForm = $("#comp-chat-form");
  const chatInput = $("#comp-chat-input");
  chatForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    const msg = chatInput.value;
    chatInput.value = "";
    sendCompanionChat(msg, "chat");
  });
  $$("[data-prompt]").forEach((btn) =>
    btn.addEventListener("click", () => sendCompanionChat(btn.dataset.prompt, "chat")),
  );

  $("#btn-voice-mic").addEventListener("click", () => {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      showToast("SpeechRecognition unavailable; type in the chat box");
      return;
    }
    const rec = new SR();
    rec.lang = "en-US";
    rec.interimResults = false;
    $("#btn-voice-mic").textContent = "Listening...";
    rec.onresult = (ev) => {
      $("#btn-voice-mic").textContent = "Voice Mic";
      sendCompanionChat(ev.results[0][0].transcript, "voice");
    };
    rec.onerror = () => { $("#btn-voice-mic").textContent = "Voice Mic"; };
    rec.onend = () => { $("#btn-voice-mic").textContent = "Voice Mic"; };
    rec.start();
  });

  $("#comp-llm-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    try {
      const comp = await apiJson("/api/companion/llm", {
        method: "POST",
        body: JSON.stringify({
          base_url: $("#llm-base-url").value.trim(),
          model: $("#llm-model").value.trim(),
          api_key: $("#llm-api-key").value.trim() || undefined,
          enabled: true,
        }),
      });
      $("#llm-api-key").value = "";
      renderCompanionState(comp);
      showToast(comp.llm_enabled ? `LLM connected (${comp.llm_config?.model})` : "Provide API key or localhost URL");
    } catch (e) {
      showToast(`LLM error: ${e.message}`);
    }
  });
  $("#btn-llm-disconnect").addEventListener("click", async () => {
    renderCompanionState(
      await apiJson("/api/companion/llm", { method: "POST", body: JSON.stringify({ enabled: false }) }),
    );
    showToast("Switched to offline RuleBasedDirector");
  });

  // Policy library filters & search
  $$("[data-pol-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.policyFilter = btn.dataset.polFilter;
      $$("[data-pol-filter]").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-pressed", String(active));
      });
      renderPolicyCatalog();
    });
  });
  $("#pol-search").addEventListener("input", (ev) => {
    state.policyQuery = ev.target.value;
    renderPolicyCatalog();
  });
  $("#btn-reload-catalog").addEventListener("click", loadPolicyCatalog);

  // Training & Arena events
  $("#btn-reload-runs").addEventListener("click", loadRunsAndSkills);
  $("#chart-metric-select").addEventListener("change", () =>
    curveChart.render(state.selectedRun, state.runMetrics, $("#chart-metric-select").value),
  );
  ["#tr-skill", "#tr-target", "#tr-gpu", "#tr-iters"].forEach((s) =>
    $(s).addEventListener("change", updateTrainCommand),
  );
  $("#btn-copy-train-cmd").addEventListener("click", () =>
    copyText($("#tr-cmd-out").textContent, "training command"),
  );

  // Hardware & Fleet events
  $("#btn-refresh-fleet").addEventListener("click", () => loadFleetPlan(true));
  $("#btn-copy-hf-fleet").addEventListener("click", () =>
    copyText($("#hf-fleet-cmd").textContent, "Hugging Face fleet push command"),
  );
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
      showToast("ONNX contract verified");
    } catch (e) {
      $("#hw-dryrun-out").textContent = `Validation refused deploy:\n${e.message}`;
      showToast("Validation failed");
    }
  });
  $("#btn-hw-rehearse").addEventListener("click", async () => {
    $("#hw-rehearse-out").textContent = "Rehearsing ONNX bundles and robotd socket RPC...";
    try {
      const rep = await apiJson("/api/hardware/rehearse", {
        method: "POST",
        body: JSON.stringify({
          host: $("#hw-rehearse-host").value.trim() || "microduck.local",
          hf_user: $("#hw-hf-user").value.trim() || "radfordben",
        }),
      });
      const sr = rep.socket_rehearsal;
      const lines = [
        `Socket RPC (${sr.mode} @ ${sr.socket_path}): ${sr.passed ? "PASS" : "FAIL"} (${sr.checks.length} checks)`,
        `Hardware-ready (${rep.passing_bundles.length}): ${rep.passing_bundles.join(", ")}`,
        `Flagged (${rep.flagged_bundles.length}): ${rep.flagged_bundles.join(", ") || "none"}`,
      ];
      $("#hw-rehearse-out").textContent = lines.join("\n");
      showToast(`Rehearsal passed: ${rep.passing_bundles.length} bundles ready`);
    } catch (e) {
      $("#hw-rehearse-out").textContent = `Rehearsal failed:\n${e.message}`;
    }
  });

  // Modal backdrop click fallback
  $("#modal-dialog").addEventListener("click", (ev) => {
    if (ev.target === ev.currentTarget) ev.currentTarget.close();
  });
}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
async function boot() {
  wireUI();
  initSensorWidgets();
  stage.resize();
  stage.start();
  connectWs();
  await Promise.all([
    stage.loadMeshes(),
    loadEmotions(),
    loadPolicyCatalog(),
  ]);
  Promise.allSettled([
    loadRunsAndSkills(),
    loadArenaScores(),
    loadHardware(),
  ]).catch(() => {});
}

boot().catch((e) => console.error("MargotDuck Hub boot error:", e));
