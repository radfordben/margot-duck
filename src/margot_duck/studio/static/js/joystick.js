// Tactile 2D virtual thumbstick for driving MargotDuck (vx forward/back, vyaw turn).

export class DriveJoystick {
  constructor(padEl, knobEl, { maxVx = 0.4, maxVyaw = 1.0, onChange }) {
    this.pad = padEl;
    this.knob = knobEl;
    this.maxVx = maxVx;
    this.maxVyaw = maxVyaw;
    this.onChange = onChange;
    this.activePointer = null;
    this._bind();
  }

  _bind() {
    if (!this.pad) return;
    this.pad.addEventListener("pointerdown", (ev) => {
      this.activePointer = ev.pointerId;
      this.pad.setPointerCapture(ev.pointerId);
      this.pad.classList.add("dragging");
      this._updateFromPointer(ev);
    });
    this.pad.addEventListener("pointermove", (ev) => {
      if (this.activePointer !== ev.pointerId) return;
      this._updateFromPointer(ev);
    });
    const release = (ev) => {
      if (this.activePointer !== ev.pointerId) return;
      this.activePointer = null;
      this.pad.classList.remove("dragging");
      this.setVisual(0, 0);
      this.onChange?.(0, 0);
    };
    this.pad.addEventListener("pointerup", release);
    this.pad.addEventListener("pointercancel", release);
  }

  _updateFromPointer(ev) {
    const rect = this.pad.getBoundingClientRect();
    const radius = rect.width * 0.36;
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    let dx = ev.clientX - cx;
    let dy = ev.clientY - cy;
    const dist = Math.hypot(dx, dy);
    if (dist > radius) {
      dx = (dx / dist) * radius;
      dy = (dy / dist) * radius;
    }
    const nx = dx / radius; // +right, -left
    const ny = -dy / radius; // +up (forward), -down (back)
    const dead = 0.08;
    const vx = Math.abs(ny) < dead ? 0 : Number((ny * this.maxVx).toFixed(2));
    const vyaw = Math.abs(nx) < dead ? 0 : Number((-nx * this.maxVyaw).toFixed(2));
    this.knob.style.transform = `translate(${dx.toFixed(1)}px, ${dy.toFixed(1)}px)`;
    this.onChange?.(vx, vyaw);
  }

  setVisual(vx, vyaw) {
    if (!this.pad || !this.knob) return;
    const radius = (this.pad.clientWidth || 128) * 0.36;
    const nx = Math.max(-1, Math.min(1, -vyaw / this.maxVyaw));
    const ny = Math.max(-1, Math.min(1, vx / this.maxVx));
    this.knob.style.transform = `translate(${(nx * radius).toFixed(1)}px, ${(-ny * radius).toFixed(1)}px)`;
  }
}
