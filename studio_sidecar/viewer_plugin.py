"""Viewer-thread Dear ImGui panel for MargotDuck inside MuJoCo Studio sidecar."""

from __future__ import annotations

import messages as user_messages
from mujoco.studio import messages, plugin
from mujoco.studio.app import plugins as app_plugins

imgui = app_plugins.imgui

SKILL_LABELS: dict[str, str] = {
    "s0-colab": "S0 21-Emotion",
    "spin-colab": "Spin 360 (PASS)",
    "waddle-dance-colab": "Waddle Dance (PASS)",
    "sneak-colab": "Sneak Crouch (PASS)",
    "kick-left-colab": "Kick Left (PASS)",
    "kick-right-colab": "Kick Right (PASS)",
    "bow-colab": "Bow (PASS)",
    "nod-dance-colab": "Nod Dance (PASS)",
    "hop-colab": "Hop (PASS)",
    "sprint-colab": "Sprint (PASS)",
    "one-leg-colab": "One Leg (PASS)",
    "velstand-colab": "Walk + Recover",
    "sit-stand-colab": "Sit / Stand",
    "ground-pick-colab": "Ground Pick",
    "roulade-colab": "Roulade (FAIL)",
}


class MargotViewerPlugin(plugin.ViewerPlugin):
    """MargotDuck Skill Deck: one-click skill swap, velocity teleop, and BAM M6 gauges."""

    vx: float = 0.0
    vy: float = 0.0
    vyaw: float = 0.0
    emotion: str = "neutral"
    backlash: bool = True
    vin: float = 7.4
    telemetry: user_messages.MargotTelemetry = user_messages.MargotTelemetry()
    window_open: bool = True

    @messages.handler
    def on_telemetry(self, snapshot: user_messages.MargotTelemetry) -> None:
        self.telemetry = snapshot

    def _send_teleop(self) -> None:
        self.viewer.send_to_sim(
            user_messages.TeleopConfig(
                vx=self.vx,
                vy=self.vy,
                vyaw=self.vyaw,
                emotion=self.emotion,
                backlash=self.backlash,
                vin=self.vin,
            )
        )

    def _build_telemetry_gui(self) -> None:
        t = self.telemetry
        imgui.TextUnformatted(f"Active Skill: {t.active_skill}")
        imgui.TextUnformatted(f"Status: {t.status_note}")
        if imgui.BeginTable("MargotTelemetryTable", 2):
            rows = (
                ("Sim Time", f"{t.sim_time:.2f} s"),
                ("Trunk Z", f"{t.trunk_z:.3f} m"),
                ("Tilt", f"{t.tilt_deg:.1f} deg"),
                ("Forward Vx", f"{t.vx:+.2f} m/s"),
                ("Peak Torque", f"{t.peak_torque_nm:.2f} / 0.64 Nm"),
                ("Battery V_eff", f"{t.vin_eff:.2f} V"),
            )
            for label, val in rows:
                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.TextUnformatted(label)
                imgui.TableNextColumn()
                imgui.TextUnformatted(val)
            imgui.EndTable()

    def _build_skills_gui(self) -> None:
        t = self.telemetry
        skills = t.available_skills or tuple(SKILL_LABELS.keys())
        imgui.TextUnformatted("Acquired Skills (Click to Hot-Swap)")
        if imgui.BeginTable("MargotSkillsGrid", 2):
            for idx, name in enumerate(skills):
                if idx % 2 == 0:
                    imgui.TableNextRow()
                imgui.TableNextColumn()
                label = SKILL_LABELS.get(name, name)
                prefix = "* " if name == t.active_skill else ""
                if imgui.Button(f"{prefix}{label}##skill_{name}"):
                    self.viewer.send_to_sim(user_messages.SkillCommand(skill_name=name))
            imgui.EndTable()

    def _build_teleop_gui(self) -> None:
        imgui.TextUnformatted("Velocity Teleop & BAM M6")
        changed = False
        vx_c, self.vx = imgui.SliderFloat("Vx (m/s)##vx", self.vx, -0.40, 0.40)
        vy_c, self.vy = imgui.SliderFloat("Vy (m/s)##vy", self.vy, -0.30, 0.30)
        vw_c, self.vyaw = imgui.SliderFloat("Yaw (r/s)##vyaw", self.vyaw, -1.00, 1.00)
        if imgui.Button("Stop Motion##stop_twist"):
            self.vx = 0.0
            self.vy = 0.0
            self.vyaw = 0.0
            changed = True

        bl_c, self.backlash = imgui.Checkbox("+-1 deg Gear Backlash##backlash", self.backlash)
        vin_c, self.vin = imgui.SliderFloat("LiPo Supply (V)##vin", self.vin, 6.2, 8.4)

        if changed or vx_c or vy_c or vw_c or bl_c or vin_c:
            self._send_teleop()

    def _build_actions_gui(self) -> None:
        imgui.TextUnformatted("Forced Spawns & Shoves")
        if imgui.BeginTable("MargotActionsGrid", 2):
            buttons = (
                ("Spawn Standing", "reset_standing"),
                ("Spawn Sitting", "reset_sitting"),
                ("Spawn Face Down", "reset_face_down"),
                ("Spawn Face Up", "reset_face_up"),
                ("Lateral Shove", "shove_side"),
                ("Hard Shove", "shove_hard"),
            )
            for idx, (label, kind) in enumerate(buttons):
                if idx % 2 == 0:
                    imgui.TableNextRow()
                imgui.TableNextColumn()
                if imgui.Button(f"{label}##act_{kind}"):
                    self.viewer.send_to_sim(user_messages.SimActionEvent(kind=kind))
            imgui.EndTable()

    def _build_emotions_gui(self) -> None:
        t = self.telemetry
        emotions = t.available_emotions
        if not emotions:
            return
        if imgui.CollapsingHeader(f"S0 21-Emotion Deck ({t.emotion})###S0EmotionHeader"):
            imgui.TextUnformatted(f"Gait/Emote Gate: {t.s0_gate:.2f}")
            if imgui.BeginTable("MargotEmotionsGrid", 3):
                for idx, emo in enumerate(emotions):
                    if idx % 3 == 0:
                        imgui.TableNextRow()
                    imgui.TableNextColumn()
                    prefix = "* " if emo == t.emotion else ""
                    if imgui.Button(f"{prefix}{emo}##emo_{emo}"):
                        self.emotion = emo
                        self._send_teleop()
                imgui.EndTable()

    def build_gui(self) -> None:
        if not self.window_open:
            return
        expanded, self.window_open = imgui.Begin(
            "MargotDuck Skill Deck###MargotSkillDeckWindow",
            self.window_open,
        )
        try:
            if not expanded:
                return
            self._build_telemetry_gui()
            imgui.Separator()
            self._build_skills_gui()
            imgui.Separator()
            self._build_teleop_gui()
            imgui.Separator()
            self._build_actions_gui()
            imgui.Separator()
            self._build_emotions_gui()
        finally:
            imgui.End()

    @messages.handler
    def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
        del event
        self.build_gui()
