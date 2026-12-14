// 50 Hz BAM M6 Oscilloscope + Interactive Hoverable SVG Learning Curve Explorer.

export class Oscilloscope {
  constructor(canvas) {
    this.canvas = canvas;
    this.history = [];
    this.maxPts = 220;
  }

  push(tilt, torque, vx) {
    this.history.push({ tilt: tilt || 0, torque: torque || 0, vx: vx || 0 });
    if (this.history.length > this.maxPts) this.history.shift();
  }

  draw() {
    if (!this.canvas || this.canvas.offsetParent === null) return;
    const dpr = window.devicePixelRatio || 1;
    const cw = this.canvas.clientWidth;
    const ch = this.canvas.clientHeight;
    if (!cw || !ch) return;

    const w = (this.canvas.width = Math.round(cw * dpr));
    const h = (this.canvas.height = Math.round(ch * dpr));
    const ctx = this.canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    if (this.history.length < 2) return;

    const isLight = document.documentElement.dataset.theme === "light";
    ctx.strokeStyle = isLight ? "rgba(23,25,28,0.08)" : "rgba(255,255,255,0.07)";
    ctx.lineWidth = 1;
    for (const frac of [0.25, 0.5, 0.75]) {
      const y = h * frac;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    // XL330 0.65 Nm limit reference line (scale 0..0.80 Nm)
    const limitY = h * (1 - 0.65 / 0.8);
    ctx.save();
    ctx.setLineDash([5 * dpr, 5 * dpr]);
    ctx.strokeStyle = "rgba(229, 93, 84, 0.5)";
    ctx.beginPath();
    ctx.moveTo(0, limitY);
    ctx.lineTo(w, limitY);
    ctx.stroke();
    ctx.restore();

    const plot = (getter, color, maxVal, minVal = 0) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.7 * dpr;
      ctx.beginPath();
      this.history.forEach((pt, i) => {
        const x = (i / (this.maxPts - 1)) * w;
        const norm = Math.max(0, Math.min(1, (getter(pt) - minVal) / (maxVal - minVal)));
        const y = h * (1 - norm * 0.88 - 0.06);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };

    plot((p) => p.tilt, "#e6922e", 60, 0);
    plot((p) => p.torque, "#e55d54", 0.8, 0);
    plot((p) => p.vx, "#34c77b", 0.55, -0.45);
  }
}

export class LearningCurveChart {
  constructor(svgEl, summaryEl, tooltipEl) {
    this.svg = svgEl;
    this.summary = summaryEl;
    this.tooltip = tooltipEl;
    this._points = [];
    this._bindHover();
  }

  render(runName, rows, metricKey) {
    const valid = (rows || []).filter((r) => typeof r[metricKey] === "number" && Number.isFinite(r[metricKey]));
    this._points = [];
    if (this.tooltip) this.tooltip.hidden = true;

    const svgNS = "http://www.w3.org/2000/svg";
    const makeSvg = (tag, attrs = {}, text = null) => {
      const n = document.createElementNS(svgNS, tag);
      for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
      if (text !== null) n.textContent = text;
      return n;
    };

    if (valid.length < 2) {
      this.svg.replaceChildren(
        makeSvg(
          "text",
          { x: 450, y: 135, fill: "var(--text-muted)", "font-family": "var(--font-mono)", "font-size": 13, "text-anchor": "middle" },
          `No '${metricKey}' series logged for ${runName || "this run"}.`,
        ),
      );
      if (this.summary) {
        const avail = rows?.[0] ? Object.keys(rows[0]).join(", ") : "none";
        this.summary.textContent = `Available keys: ${avail}`;
      }
      return;
    }

    const W = 900;
    const H = 260;
    const padL = 66;
    const padR = 20;
    const padT = 18;
    const padB = 30;

    const xs = valid.map((r, i) => r.step ?? r.total_timesteps ?? r.iteration ?? i);
    const ys = valid.map((r) => r[metricKey]);
    const xMin = Math.min(...xs);
    const xMax = Math.max(...xs) || 1;
    const yMin = Math.min(...ys);
    const yMax = Math.max(...ys);
    const ySpan = yMax - yMin || 1;

    const mapX = (x) => padL + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * (W - padL - padR);
    const mapY = (y) => padT + (1 - (y - yMin) / ySpan) * (H - padT - padB);

    this._points = valid.map((r, i) => ({
      x: xs[i],
      y: ys[i],
      px: mapX(xs[i]),
      py: mapY(ys[i]),
      metricKey,
    }));

    const nodes = [];
    const defs = makeSvg("defs");
    const grad = makeSvg("linearGradient", { id: "curveGradV4", x1: 0, y1: 0, x2: 0, y2: 1 });
    grad.appendChild(makeSvg("stop", { offset: "0%", "stop-color": "var(--accent)", "stop-opacity": "0.26" }));
    grad.appendChild(makeSvg("stop", { offset: "100%", "stop-color": "var(--accent)", "stop-opacity": "0.01" }));
    defs.appendChild(grad);
    nodes.push(defs);

    for (let i = 0; i <= 4; i++) {
      const v = yMin + (ySpan * i) / 4;
      const y = mapY(v);
      nodes.push(
        makeSvg("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: "var(--border)", "stroke-width": 1 }),
      );
      nodes.push(
        makeSvg(
          "text",
          { x: padL - 8, y: y + 4, fill: "var(--text-muted)", "font-family": "var(--font-mono)", "font-size": 10.5, "text-anchor": "end" },
          v.toFixed(Math.abs(v) < 10 ? 3 : 1),
        ),
      );
    }

    const ptsStr = this._points.map((p) => `${p.px.toFixed(1)},${p.py.toFixed(1)}`).join(" ");
    const areaStr = `${this._points[0].px.toFixed(1)},${H - padB} ${ptsStr} ${this._points[this._points.length - 1].px.toFixed(1)},${H - padB}`;

    nodes.push(makeSvg("polygon", { points: areaStr, fill: "url(#curveGradV4)" }));
    nodes.push(makeSvg("polyline", { points: ptsStr, fill: "none", stroke: "var(--accent)", "stroke-width": 2.4, "stroke-linejoin": "round" }));
    nodes.push(makeSvg("text", { x: padL, y: H - 8, fill: "var(--text-muted)", "font-family": "var(--font-mono)", "font-size": 10.5 }, xMin.toLocaleString()));
    nodes.push(makeSvg("text", { x: W - padR, y: H - 8, fill: "var(--text-muted)", "font-family": "var(--font-mono)", "font-size": 10.5, "text-anchor": "end" }, `${xMax.toLocaleString()} steps`));

    // Hover crosshair elements
    this._hoverLine = makeSvg("line", { x1: 0, y1: padT, x2: 0, y2: H - padB, stroke: "var(--text-muted)", "stroke-dasharray": "4 4", opacity: 0 });
    this._hoverDot = makeSvg("circle", { cx: 0, cy: 0, r: 4.5, fill: "var(--accent)", stroke: "var(--surface)", "stroke-width": 2, opacity: 0 });
    nodes.push(this._hoverLine, this._hoverDot);

    this.svg.replaceChildren(...nodes);

    if (this.summary) {
      const first = ys[0];
      const last = ys[ys.length - 1];
      this.summary.textContent = `${valid.length} points · start ${first.toFixed(4)} -> final ${last.toFixed(4)} · min ${yMin.toFixed(4)} · max ${yMax.toFixed(4)}`;
    }
  }

  _bindHover() {
    if (!this.svg) return;
    this.svg.addEventListener("pointermove", (ev) => {
      if (!this._points.length || !this._hoverLine || !this._hoverDot) return;
      const rect = this.svg.getBoundingClientRect();
      const sx = ((ev.clientX - rect.left) / rect.width) * 900;
      let best = this._points[0];
      let bestDist = Infinity;
      for (const pt of this._points) {
        const d = Math.abs(pt.px - sx);
        if (d < bestDist) {
          bestDist = d;
          best = pt;
        }
      }
      this._hoverLine.setAttribute("x1", best.px.toFixed(1));
      this._hoverLine.setAttribute("x2", best.px.toFixed(1));
      this._hoverLine.setAttribute("opacity", "0.7");
      this._hoverDot.setAttribute("cx", best.px.toFixed(1));
      this._hoverDot.setAttribute("cy", best.py.toFixed(1));
      this._hoverDot.setAttribute("opacity", "1");

      if (this.tooltip) {
        this.tooltip.hidden = false;
        this.tooltip.textContent = `step ${best.x.toLocaleString()} · ${best.metricKey} = ${best.y.toFixed(4)}`;
        const leftPct = Math.min(72, Math.max(4, (best.px / 900) * 100));
        this.tooltip.style.left = `${leftPct}%`;
        this.tooltip.style.top = "14px";
      }
    });

    this.svg.addEventListener("pointerleave", () => {
      if (this._hoverLine) this._hoverLine.setAttribute("opacity", "0");
      if (this._hoverDot) this._hoverDot.setAttribute("opacity", "0");
      if (this.tooltip) this.tooltip.hidden = true;
    });
  }
}
