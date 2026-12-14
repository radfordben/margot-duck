// Instant Cmd+K / Ctrl+K Command Palette in a native <dialog closedby="any">.

import { el } from "./api.js";

export class CommandPalette {
  constructor(dialogEl, inputEl, listEl, getActions) {
    this.dialog = dialogEl;
    this.input = inputEl;
    this.list = listEl;
    this.getActions = getActions;
    this.filtered = [];
    this.selectedIdx = 0;
    this._bind();
  }

  open() {
    if (!this.dialog) return;
    this.input.value = "";
    this.selectedIdx = 0;
    this._render();
    if (!this.dialog.open) this.dialog.showModal();
    this.input.focus();
  }

  close() {
    if (this.dialog?.open) this.dialog.close();
  }

  _bind() {
    if (!this.dialog || !this.input) return;
    window.addEventListener("keydown", (ev) => {
      if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "k") {
        ev.preventDefault();
        if (this.dialog.open) this.close();
        else this.open();
      }
    });
    this.input.addEventListener("input", () => {
      this.selectedIdx = 0;
      this._render();
    });
    this.input.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowDown") {
        ev.preventDefault();
        this.selectedIdx = Math.min(this.filtered.length - 1, this.selectedIdx + 1);
        this._highlight();
      } else if (ev.key === "ArrowUp") {
        ev.preventDefault();
        this.selectedIdx = Math.max(0, this.selectedIdx - 1);
        this._highlight();
      } else if (ev.key === "Escape") {
        ev.preventDefault();
        this.close();
      } else if (ev.key === "Enter") {
        ev.preventDefault();
        const item = this.filtered[this.selectedIdx];
        if (item) {
          this.close();
          item.run();
        }
      }
    });
    this.dialog.addEventListener("click", (ev) => {
      if (ev.target === this.dialog) this.close();
    });
  }

  _render() {
    const q = this.input.value.trim().toLowerCase();
    const all = this.getActions();
    this.filtered = q
      ? all.filter((a) => `${a.label} ${a.category} ${a.keywords || ""}`.toLowerCase().includes(q))
      : all;
    this.filtered = this.filtered.slice(0, 36);

    if (this.filtered.length === 0) {
      this.list.replaceChildren(
        el("div", { className: "hint", textContent: "No matching actions, skills, or emotions." }),
      );
      return;
    }

    const nodes = this.filtered.map((item, idx) =>
      el(
        "button",
        {
          type: "button",
          className: `palette-item${idx === this.selectedIdx ? " selected" : ""}`,
          onclick: () => {
            this.close();
            item.run();
          },
        },
        [
          el("span", { textContent: item.label }),
          el("span", { className: "palette-item-cat", textContent: item.category }),
        ],
      ),
    );
    this.list.replaceChildren(...nodes);
  }

  _highlight() {
    const items = Array.from(this.list.children);
    items.forEach((node, idx) => {
      const sel = idx === this.selectedIdx;
      node.classList.toggle("selected", sel);
      if (sel) node.scrollIntoView({ block: "nearest" });
    });
  }
}
