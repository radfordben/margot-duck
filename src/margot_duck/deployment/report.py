"""Self-contained interactive HTML training progress & learning curve dashboard.

Reads one or more local run folders (`runs/<name>/run_meta.json`, `metrics.jsonl`,
and optional `eval_report.json` / `contact_sheet.png`) and produces a single
portable HTML file with interactive SVG charts for:
  - Episode return & episode length (with multi-run comparison overlay)
  - Physical stability (mean tilt, trunk height, policy exploration std, peak torque)
  - Per-term reward & penalty breakdown (`diag/<term>`) with sign-invariant status
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ReportResult:
    html_path: Path
    runs_included: list[str]
    total_points: int


def _load_run(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    meta_path = run_dir / "run_meta.json"
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics.jsonl not found in {run_dir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Optional contact sheet image embedded as data URI so the HTML is 100% standalone
    contact_uri: str | None = None
    for cand in (
        run_dir / "contact_sheet.png",
        run_dir / "render" / "contact_sheet.png",
        run_dir.parent.parent / "renders" / run_dir.name / "contact_sheet.png",
    ):
        if cand.exists():
            b64 = base64.b64encode(cand.read_bytes()).decode("ascii")
            contact_uri = f"data:image/png;base64,{b64}"
            break

    eval_data = None
    for ecand in (run_dir / "eval_report.json", run_dir / "eval.json"):
        if ecand.exists():
            eval_data = json.loads(ecand.read_text(encoding="utf-8"))
            break

    return {
        "name": meta.get("run_name") or run_dir.name,
        "skill": meta.get("skill", "unknown"),
        "status": meta.get("status", "unknown"),
        "description": meta.get("description", ""),
        "wall_seconds": meta.get("wall_seconds"),
        "steps_per_sec": meta.get("steps_per_sec"),
        "use_symmetry": meta.get("use_symmetry"),
        "rows": rows,
        "contact_sheet": contact_uri,
        "eval": eval_data,
    }


def generate_training_report(run_dirs: list[Path], output_html: Path) -> ReportResult:
    """Build a standalone interactive HTML learning dashboard for one or more runs."""
    if not run_dirs:
        raise ValueError("Provide at least one run directory")
    runs = [_load_run(Path(d)) for d in run_dirs]
    total_points = sum(len(r["rows"]) for r in runs)
    payload_json = json.dumps(runs)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Margot Duck — Training Progress & Learning Report</title>
  <style>
    :root {{
      --bg: #0b0f17; --card: #131a27; --border: #243047;
      --text: #e6edf7; --muted: #8fa1bf; --accent: #f5b942;
      --c0: #38bdf8; --c1: #34d399; --c2: #f59e0b; --c3: #f472b6; --c4: #a78bfa; --c5: #fb7185;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg); color: var(--text); padding: 24px; line-height: 1.45;
    }}
    .wrap {{ max-width: 1240px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
      border-bottom: 1px solid var(--border); padding-bottom: 12px; gap: 12px;
    }}
    h1 {{ font-size: 20px; font-weight: 700; }}
    .sub {{ font-size: 13px; color: var(--muted); }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }}
    .chart-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 14px; }}
    .card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
    }}
    .card h2 {{ font-size: 13px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 10px; }}
    .kpi-val {{ font-size: 24px; font-weight: 700; font-family: ui-monospace, monospace; }}
    .kpi-meta {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
    select, button {{
      background: #1a2438; color: var(--text); border: 1px solid var(--border);
      border-radius: 7px; padding: 6px 10px; font-size: 13px; cursor: pointer;
    }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 8px; font-size: 12px; color: var(--muted); }}
    .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; }}
    svg {{ width: 100%; height: 220px; display: block; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; font-family: ui-monospace, monospace; }}
    th, td {{ text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); }}
    th {{ color: var(--muted); font-family: inherit; font-weight: 600; }}
    img.sheet {{ width: 100%; border-radius: 8px; border: 1px solid var(--border); margin-top: 8px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Margot Duck Training Progress</h1>
        <div class="sub" id="subtitle"></div>
      </div>
      <div class="controls">
        <label class="sub">Inspect run:</label>
        <select id="run-select"></select>
      </div>
    </header>

    <section class="kpi-grid" id="kpis"></section>

    <section class="chart-grid">
      <div class="card"><h2>Episode Return (ep_rew_mean)</h2><div class="legend" id="leg-rew"></div><svg id="svg-rew" viewBox="0 0 540 220"></svg></div>
      <div class="card"><h2>Episode Length (steps, 50 Hz)</h2><div class="legend" id="leg-len"></div><svg id="svg-len" viewBox="0 0 540 220"></svg></div>
      <div class="card"><h2>Mean Trunk Tilt (deg, lower is calmer)</h2><div class="legend" id="leg-tilt"></div><svg id="svg-tilt" viewBox="0 0 540 220"></svg></div>
      <div class="card"><h2>Policy Exploration Std (deg) &amp; Trunk Height (m)</h2><div class="legend" id="leg-std"></div><svg id="svg-std" viewBox="0 0 540 220"></svg></div>
    </section>

    <section class="card">
      <h2>Per-Term Reward &amp; Penalty Breakdown (selected run)</h2>
      <div class="legend" id="leg-terms"></div>
      <svg id="svg-terms" viewBox="0 0 1120 240"></svg>
      <div style="margin-top: 12px; overflow-x: auto;">
        <table id="terms-table"></table>
      </div>
    </section>

    <section class="card" id="sheet-card" style="display:none;">
      <h2>Visual Verification Contact Sheet</h2>
      <img class="sheet" id="sheet-img" alt="Rollout contact sheet" />
    </section>
  </div>

  <script>
    const RUNS = {payload_json};
    const COLORS = ["#38bdf8", "#34d399", "#f59e0b", "#f472b6", "#a78bfa", "#fb7185", "#22d3ee", "#facc15"];

    function drawMultiLine(svgEl, seriesList, yLabel) {{
      const W = svgEl.viewBox.baseVal.width || 540;
      const H = svgEl.viewBox.baseVal.height || 220;
      const pad = {{ l: 54, r: 16, t: 12, b: 30 }};
      const allPts = seriesList.flatMap(s => s.points).filter(p => p.y !== null && Number.isFinite(p.y));
      if (!allPts.length) {{
        svgEl.innerHTML = `<text x="50%" y="50%" text-anchor="middle" fill="#8fa1bf" font-size="13">No data logged</text>`;
        return;
      }}
      const xMin = Math.min(...allPts.map(p => p.x));
      const xMax = Math.max(xMin + 1, ...allPts.map(p => p.x));
      let yMin = Math.min(...allPts.map(p => p.y));
      let yMax = Math.max(...allPts.map(p => p.y));
      if (Math.abs(yMax - yMin) < 1e-6) {{ yMin -= 1; yMax += 1; }}
      const yPad = (yMax - yMin) * 0.08;
      yMin -= yPad; yMax += yPad;

      const sx = x => pad.l + ((x - xMin) / (xMax - xMin)) * (W - pad.l - pad.r);
      const sy = y => H - pad.b - ((y - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);

      let out = "";
      for (let i = 0; i <= 4; i++) {{
        const yv = yMin + (i / 4) * (yMax - yMin);
        const py = sy(yv);
        out += `<line x1="${{pad.l}}" y1="${{py}}" x2="${{W - pad.r}}" y2="${{py}}" stroke="#1e293b" stroke-width="1"/>`;
        out += `<text x="${{pad.l - 6}}" y="${{py + 4}}" text-anchor="end" fill="#8fa1bf" font-size="11">${{yv.toFixed(Math.abs(yv) >= 100 ? 0 : 2)}}</text>`;
      }}
      if (yMin < 0 && yMax > 0) {{
        const y0 = sy(0);
        out += `<line x1="${{pad.l}}" y1="${{y0}}" x2="${{W - pad.r}}" y2="${{y0}}" stroke="#475569" stroke-dasharray="4 3" stroke-width="1"/>`;
      }}
      for (let i = 0; i <= 4; i++) {{
        const xv = xMin + (i / 4) * (xMax - xMin);
        const px = sx(xv);
        out += `<text x="${{px}}" y="${{H - 8}}" text-anchor="middle" fill="#8fa1bf" font-size="11">${{(xv / 1000).toFixed(0)}}k</text>`;
      }}
      seriesList.forEach((s, idx) => {{
        const pts = s.points.filter(p => p.y !== null && Number.isFinite(p.y));
        if (!pts.length) return;
        const d = pts.map((p, i) => `${{i === 0 ? "M" : "L"}}${{sx(p.x).toFixed(1)}},${{sy(p.y).toFixed(1)}}`).join(" ");
        out += `<path d="${{d}}" fill="none" stroke="${{s.color || COLORS[idx % COLORS.length]}}" stroke-width="2.2" />`;
      }});
      svgEl.innerHTML = out;
    }}

    function renderLegend(el, items) {{
      el.innerHTML = items.map(it => `<span><span class="dot" style="background:${{it.color}}"></span>${{it.label}}</span>`).join("");
    }}

    const sel = document.getElementById("run-select");
    RUNS.forEach((r, idx) => {{
      const opt = document.createElement("option");
      opt.value = idx;
      opt.textContent = `${{r.name}} (${{r.skill}}, ${{r.rows.length}} rollouts)`;
      sel.appendChild(opt);
    }});
    sel.value = String(RUNS.length - 1);
    document.getElementById("subtitle").textContent = `Comparing ${{RUNS.length}} run(s) · ${{RUNS.map(r => r.name).join(" vs ")}}`;

    function renderAllCharts() {{
      const mkSeries = fn => RUNS.map((r, i) => ({{
        label: r.name,
        color: COLORS[i % COLORS.length],
        points: r.rows.map(row => ({{ x: row.step, y: fn(row) }})),
      }}));
      const rewS = mkSeries(r => r.ep_rew_mean);
      const lenS = mkSeries(r => r.ep_len_mean);
      const tiltS = mkSeries(r => r.tilt_deg_mean);
      const stdS = mkSeries(r => r.policy_std_deg !== undefined && r.policy_std_deg !== null ? r.policy_std_deg : (r.trunk_z_mean * 100));

      renderLegend(document.getElementById("leg-rew"), rewS);
      renderLegend(document.getElementById("leg-len"), lenS);
      renderLegend(document.getElementById("leg-tilt"), tiltS);
      renderLegend(document.getElementById("leg-std"), stdS);

      drawMultiLine(document.getElementById("svg-rew"), rewS);
      drawMultiLine(document.getElementById("svg-len"), lenS);
      drawMultiLine(document.getElementById("svg-tilt"), tiltS);
      drawMultiLine(document.getElementById("svg-std"), stdS);
    }}

    function renderSelectedRun(idx) {{
      const r = RUNS[idx];
      const first = r.rows[0] || {{}};
      const last = r.rows[r.rows.length - 1] || {{}};
      document.getElementById("kpis").innerHTML = `
        <div class="card"><h2>Run &amp; Skill</h2><div class="kpi-val">${{r.name}}</div><div class="kpi-meta">skill=${{r.skill}} · sym=${{r.use_symmetry}} · ${{r.steps_per_sec || "—"}} sps</div></div>
        <div class="card"><h2>Episode Return</h2><div class="kpi-val">${{last.ep_rew_mean ?? "—"}}</div><div class="kpi-meta">start: ${{first.ep_rew_mean ?? "—"}}</div></div>
        <div class="card"><h2>Episode Length</h2><div class="kpi-val">${{last.ep_len_mean ?? "—"}} steps</div><div class="kpi-meta">start: ${{first.ep_len_mean ?? "—"}} steps</div></div>
        <div class="card"><h2>Final Tilt &amp; Std</h2><div class="kpi-val">${{last.tilt_deg_mean ?? "—"}}°</div><div class="kpi-meta">std: ${{last.policy_std_deg ?? "—"}}° · z: ${{last.trunk_z_mean ?? "—"}} m</div></div>
      `;

      const termKeys = Object.keys(last.terms || {{}});
      const termSeries = termKeys.map((k, i) => ({{
        label: k,
        color: COLORS[i % COLORS.length],
        points: r.rows.map(row => ({{ x: row.step, y: (row.terms || {{}})[k] ?? null }})),
      }}));
      renderLegend(document.getElementById("leg-terms"), termSeries);
      drawMultiLine(document.getElementById("svg-terms"), termSeries);

      const tbl = document.getElementById("terms-table");
      tbl.innerHTML = `<tr><th>Reward / Penalty Term</th><th>Start</th><th>Final</th><th>Delta</th></tr>` +
        termKeys.map(k => {{
          const s0 = (first.terms || {{}})[k] ?? 0;
          const s1 = (last.terms || {{}})[k] ?? 0;
          const d = s1 - s0;
          return `<tr><td>${{k}}</td><td>${{s0.toFixed(4)}}</td><td>${{s1.toFixed(4)}}</td><td>${{d >= 0 ? "+" : ""}}${{d.toFixed(4)}}</td></tr>`;
        }}).join("");

      const sc = document.getElementById("sheet-card");
      if (r.contact_sheet) {{
        sc.style.display = "block";
        document.getElementById("sheet-img").src = r.contact_sheet;
      }} else {{
        sc.style.display = "none";
      }}
    }}

    sel.addEventListener("change", () => renderSelectedRun(Number(sel.value)));
    renderAllCharts();
    renderSelectedRun(Number(sel.value));
  </script>
</body>
</html>
"""
    output_html = Path(output_html)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html, encoding="utf-8")
    return ReportResult(
        html_path=output_html,
        runs_included=[r["name"] for r in runs],
        total_points=total_points,
    )
