// Shared HTTP, DOM, toast, clipboard, and authentic Pollen Quack audio utilities.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

export function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[c]));
}

export function el(tag, attrs = {}, children = []) {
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

export async function apiJson(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch {
      // keep statusText
    }
    throw new Error(detail);
  }
  return res.json();
}

let toastTimer = null;
export function showToast(msg) {
  const toast = $("#toast");
  if (!toast) return;
  toast.textContent = msg;
  if (typeof toast.showPopover === "function") {
    if (!toast.matches(":popover-open")) toast.showPopover();
  } else {
    toast.hidden = false;
  }
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    if (typeof toast.hidePopover === "function") {
      if (toast.matches(":popover-open")) toast.hidePopover();
    } else {
      toast.hidden = true;
    }
  }, 2600);
}

export async function copyText(text, label = "command") {
  try {
    await navigator.clipboard.writeText(text);
    showToast(`Copied ${label}`);
  } catch {
    showToast("Clipboard unavailable");
  }
}

export function syncSliderFill(slider) {
  if (!slider) return;
  const min = Number(slider.min || 0);
  const max = Number(slider.max || 100);
  const val = Number(slider.value || 0);
  const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
  slider.style.setProperty("--slider-progress", `${Math.max(0, Math.min(100, pct)).toFixed(1)}%`);
}

// Authentic Pollen Robotics quack synthesizer playback via /api/companion/quack.wav
// with Web Audio fallback if offline.
export class QuackAudio {
  constructor() {
    this.enabled = true;
    this._variant = 0;
    this._ctx = null;
  }

  play(style = "happy") {
    if (!this.enabled) return;
    this._variant = (this._variant + 1) % 6;
    const url = `/api/companion/quack.wav?style=${encodeURIComponent(style)}&variant=${this._variant}`;
    try {
      const audio = new Audio(url);
      audio.volume = 0.65;
      audio.play().catch(() => this._fallbackSynth(style));
    } catch {
      this._fallbackSynth(style);
    }
  }

  _fallbackSynth(style) {
    try {
      if (!this._ctx) this._ctx = new (window.AudioContext || window.webkitAudioContext)();
      if (this._ctx.state === "suspended") this._ctx.resume();
      const now = this._ctx.currentTime;
      const osc = this._ctx.createOscillator();
      const filter = this._ctx.createBiquadFilter();
      const gain = this._ctx.createGain();
      osc.type = "sawtooth";
      const f0 = style === "alarm" ? 860 : style === "sleepy" ? 360 : 560;
      const f1 = style === "alarm" ? 500 : style === "sleepy" ? 260 : 820;
      osc.frequency.setValueAtTime(f0, now);
      osc.frequency.exponentialRampToValueAtTime(f1, now + 0.13);
      filter.type = "bandpass";
      filter.frequency.setValueAtTime(1100, now);
      filter.Q.setValueAtTime(3.6, now);
      gain.gain.setValueAtTime(0.001, now);
      gain.gain.linearRampToValueAtTime(0.08, now + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
      osc.connect(filter);
      filter.connect(gain);
      gain.connect(this._ctx.destination);
      osc.start(now);
      osc.stop(now + 0.15);
    } catch {
      // AudioContext blocked or unavailable
    }
  }
}
