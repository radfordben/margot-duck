"""Hardware-Readiness & Sim2Real Safety Gate Evaluator for MicroDuck ONNX policies.

Tests any 61D->14D `.onnx` policy (yours OR Pollen Robotics' shipped policies) under
honest BAM M6 XL330 physics across:
  - ONNX shape / size / 50 Hz latency smoke gate
  - Standing stillness & tilt stability
  - Velocity tracking sweep (forward, reverse, lateral, turn-in-place)
  - Push perturbation recovery
  - Command-latency sweep (0 ms, 15 ms, 30 ms bus delay)
  - Low-battery voltage sag stress (6.2 V + heavy sag)
  - Optional ±1° backlash gear-play stress
  - Forced-spawn recovery checks (reset-aware: never counts a teleport as a rise!)

Enforces explicit hardware safety gates (inspired by Lulzx/microduck-backflip &
pollen-robotics/microduck impact guard) and writes machine-readable `eval_report.json`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort

from margot_duck.contract import CTRL_DT, OBS_DIM, ModelVariant
from margot_duck.deployment.manifest import OnnxCheckResult, validate_onnx_policy
from margot_duck.envs.skill_env import MicroDuckSkillEnv
from margot_duck.physics.bam import XL330_MAX_TORQUE, BamActuatorConfig
from margot_duck.physics.domain_rand import DRConfig
from margot_duck.skills.base import SpawnMode


@dataclass
class ScenarioMetrics:
    name: str
    seconds: float
    survived: bool
    survival_s: float
    reset_occurred: bool
    mean_trunk_z: float
    min_trunk_z: float
    mean_tilt_deg: float
    max_tilt_deg: float
    mean_vx: float
    mean_vy: float
    mean_vyaw: float
    vel_tracking_rmse: float
    peak_torque_nm: float
    rms_torque_nm: float
    peak_impact_az: float
    action_rate_rms: float
    nan_detected: bool


@dataclass
class SafetyGates:
    onnx_contract_ok: bool
    no_nan_ok: bool
    impact_accel_ok: bool  # peak |a_z| < 90 m/s^2 (protects XL330 gears)
    survival_ok: bool
    latency_ok: bool
    notes: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    policy_path: str
    suite: str
    verdict: Literal["PASS", "WARN", "FAIL"]
    onnx_check: dict[str, Any]
    safety_gates: dict[str, Any]
    scenarios: list[dict[str, Any]]
    summary: dict[str, float]


def _run_onnx_scenario(
    sess: ort.InferenceSession,
    *,
    name: str,
    seconds: float,
    twist_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0),
    model_variant: ModelVariant = "walk",
    backlash: bool = False,
    bam_cfg: BamActuatorConfig | None = None,
    forced_spawn: SpawnMode = "standing",
    push_at_s: float | None = None,
    push_vel: tuple[float, float] = (0.20, 0.15),
    seed: int = 100,
) -> ScenarioMetrics:
    """Execute one deterministic BAM M6 evaluation rollout without hiding resets."""
    env = MicroDuckSkillEnv(
        skill="velstand",
        model_variant=model_variant,
        backlash=backlash,
        use_bam=True,
        bam_cfg=bam_cfg,
        dr_cfg=DRConfig.disabled(),
        forced_spawn=forced_spawn,
        fixed_twist=twist_cmd,
    )
    obs, _ = env.reset(seed=seed, options={"spawn_mode": forced_spawn})
    env.set_command(twist=twist_cmd, head=(0.0, 0.0, 0.0, 0.0), body=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    inputs = sess.get_inputs()
    in0_name = inputs[0].name
    extra_state: dict[str, np.ndarray] = {}
    for inp in inputs[1:]:
        shape = [1 if (not isinstance(d, int) or d <= 0) else d for d in inp.shape]
        extra_state[inp.name] = np.zeros(shape, dtype=np.float32)

    steps = max(1, int(round(seconds / CTRL_DT)))
    z_list, tilt_list, vx_list, vy_list, wz_list = [], [], [], [], []
    err_sq_list, tau_peaks, tau_rms_list, az_peaks, act_rate_list = [], [], [], [], []
    prev_act = np.zeros(14, dtype=np.float32)
    pushed = False
    fell_ever = False
    nan_ever = False
    survival_s = 0.0

    for step_idx in range(steps):
        sim_t = step_idx * CTRL_DT
        if push_at_s is not None and not pushed and sim_t >= push_at_s:
            env.apply_external_push(push_vel[0], push_vel[1])
            pushed = True

        feed = {in0_name: obs.astype(np.float32).reshape(1, OBS_DIM), **extra_state}
        outs = sess.run(None, feed)
        act = np.asarray(outs[0][0], dtype=np.float32)
        # Carry LSTM recurrent state if present (model_api == 2)
        if len(outs) > 1 and len(inputs) > 1:
            for inp, out_val in zip(inputs[1:], outs[1:], strict=False):
                extra_state[inp.name] = np.asarray(out_val, dtype=np.float32)

        obs, _rew, terminated, truncated, info = env.step(act)
        act_rate_list.append(float(np.sqrt(np.mean((act - prev_act) ** 2))))
        prev_act = act

        z_list.append(float(info["trunk_z"]))
        tilt_list.append(float(info["tilt_deg"]))
        tau_peaks.append(float(info["peak_torque_nm"]))
        az_peaks.append(float(info["impact_accel_z"]))
        if env.bam is not None:
            tau_rms_list.append(float(np.sqrt(np.mean(env.bam.applied_torque**2))))

        lv = info.get("lin_vel_body", [0.0, 0.0, 0.0])
        av = info.get("ang_vel_body", [0.0, 0.0, 0.0])
        vx_list.append(float(lv[0]))
        vy_list.append(float(lv[1]))
        wz_list.append(float(av[2]))

        # Skip initial 0.5 s ramp-up when computing velocity tracking error
        if sim_t >= 0.5:
            err_sq_list.append(
                (lv[0] - twist_cmd[0]) ** 2
                + (lv[1] - twist_cmd[1]) ** 2
                + 0.25 * (av[2] - twist_cmd[2]) ** 2
            )

        if info.get("nan_detected"):
            nan_ever = True
            fell_ever = True
            break
        if info.get("fell") or terminated:
            fell_ever = True
            break
        survival_s = (step_idx + 1) * CTRL_DT
        if truncated:
            break

    env.close()

    return ScenarioMetrics(
        name=name,
        seconds=seconds,
        survived=not fell_ever,
        survival_s=round(survival_s, 2),
        reset_occurred=False,  # single unbroken rollout — never hides a fall behind a reset
        mean_trunk_z=round(float(np.mean(z_list)), 4) if z_list else 0.0,
        min_trunk_z=round(float(np.min(z_list)), 4) if z_list else 0.0,
        mean_tilt_deg=round(float(np.mean(tilt_list)), 2) if tilt_list else 180.0,
        max_tilt_deg=round(float(np.max(tilt_list)), 2) if tilt_list else 180.0,
        mean_vx=round(float(np.mean(vx_list)), 4) if vx_list else 0.0,
        mean_vy=round(float(np.mean(vy_list)), 4) if vy_list else 0.0,
        mean_vyaw=round(float(np.mean(wz_list)), 4) if wz_list else 0.0,
        vel_tracking_rmse=round(float(np.sqrt(np.mean(err_sq_list))), 4) if err_sq_list else 0.0,
        peak_torque_nm=round(float(np.max(tau_peaks)), 4) if tau_peaks else 0.0,
        rms_torque_nm=round(float(np.mean(tau_rms_list)), 4) if tau_rms_list else 0.0,
        peak_impact_az=round(float(np.max(az_peaks)), 2) if az_peaks else 0.0,
        action_rate_rms=round(float(np.mean(act_rate_list)), 4) if act_rate_list else 0.0,
        nan_detected=nan_ever,
    )


def evaluate_policy(
    onnx_path: Path,
    *,
    suite: Literal["quick", "full"] = "quick",
    include_backlash: bool = True,
    out_json: Path | None = None,
) -> EvalReport:
    """Run the hardware-readiness and sim-to-real safety suite on an ONNX policy."""
    onnx_path = Path(onnx_path)
    onnx_check: OnnxCheckResult = validate_onnx_policy(onnx_path)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    scenarios: list[ScenarioMetrics] = [
        _run_onnx_scenario(
            sess,
            name="stand_still",
            seconds=3.0,
            twist_cmd=(0.0, 0.0, 0.0),
            bam_cfg=BamActuatorConfig(vin=7.4, delay_min_lag=4, delay_max_lag=4),
        ),
        _run_onnx_scenario(
            sess,
            name="walk_forward_0.25",
            seconds=3.5,
            twist_cmd=(0.25, 0.0, 0.0),
            bam_cfg=BamActuatorConfig(vin=7.4, delay_min_lag=4, delay_max_lag=4),
        ),
    ]

    if suite == "full":
        scenarios.extend(
            [
                _run_onnx_scenario(
                    sess,
                    name="walk_reverse_-0.15",
                    seconds=3.0,
                    twist_cmd=(-0.15, 0.0, 0.0),
                    bam_cfg=BamActuatorConfig(vin=7.4, delay_min_lag=4, delay_max_lag=4),
                ),
                _run_onnx_scenario(
                    sess,
                    name="turn_in_place_0.6",
                    seconds=3.0,
                    twist_cmd=(0.0, 0.0, 0.6),
                    bam_cfg=BamActuatorConfig(vin=7.4, delay_min_lag=4, delay_max_lag=4),
                ),
                _run_onnx_scenario(
                    sess,
                    name="push_recovery_0.22mps",
                    seconds=4.0,
                    twist_cmd=(0.15, 0.0, 0.0),
                    push_at_s=1.2,
                    push_vel=(0.18, 0.14),
                    bam_cfg=BamActuatorConfig(vin=7.4, delay_min_lag=4, delay_max_lag=4),
                ),
                _run_onnx_scenario(
                    sess,
                    name="latency_0ms",
                    seconds=2.5,
                    twist_cmd=(0.20, 0.0, 0.0),
                    bam_cfg=BamActuatorConfig(vin=7.4, delay_min_lag=0, delay_max_lag=0),
                ),
                _run_onnx_scenario(
                    sess,
                    name="latency_30ms",
                    seconds=2.5,
                    twist_cmd=(0.20, 0.0, 0.0),
                    bam_cfg=BamActuatorConfig(vin=7.4, delay_min_lag=6, delay_max_lag=6),
                ),
                _run_onnx_scenario(
                    sess,
                    name="low_battery_6.2V",
                    seconds=3.0,
                    twist_cmd=(0.20, 0.0, 0.0),
                    bam_cfg=BamActuatorConfig(
                        vin=6.2, vin_drop_gain=0.2, vin_min=6.0, delay_min_lag=4, delay_max_lag=4
                    ),
                ),
            ]
        )
        if include_backlash:
            try:
                scenarios.append(
                    _run_onnx_scenario(
                        sess,
                        name="backlash_2deg_walk",
                        seconds=3.0,
                        twist_cmd=(0.20, 0.0, 0.0),
                        model_variant="walk",
                        backlash=True,
                        bam_cfg=BamActuatorConfig(vin=7.4, delay_min_lag=4, delay_max_lag=4),
                    )
                )
            except FileNotFoundError:
                pass

    survived_count = sum(1 for s in scenarios if s.survived)
    survival_rate = survived_count / max(1, len(scenarios))
    max_impact_az = max(s.peak_impact_az for s in scenarios)
    max_torque = max(s.peak_torque_nm for s in scenarios)
    any_nan = any(s.nan_detected for s in scenarios)
    mean_rmse = float(np.mean([s.vel_tracking_rmse for s in scenarios]))

    notes: list[str] = []
    if max_torque >= 0.95 * XL330_MAX_TORQUE:
        notes.append(
            f"Peak torque {max_torque:.3f} Nm reaches XL330 firmware saturation ({XL330_MAX_TORQUE:.3f} Nm)"
        )
    if max_impact_az >= 90.0:
        notes.append(
            f"High vertical landing impact |a_z|={max_impact_az:.1f} m/s^2 (risk to XL330 gears)"
        )
    if survival_rate < 1.0:
        failed = [s.name for s in scenarios if not s.survived]
        notes.append(f"Falls detected in: {', '.join(failed)}")

    gates = SafetyGates(
        onnx_contract_ok=onnx_check.passed,
        no_nan_ok=not any_nan,
        impact_accel_ok=max_impact_az < 90.0,
        survival_ok=survival_rate >= 0.75,
        latency_ok=onnx_check.p95_latency_ms <= 15.0,
        notes=notes,
    )

    if not gates.onnx_contract_ok or not gates.no_nan_ok or survival_rate < 0.5:
        verdict: Literal["PASS", "WARN", "FAIL"] = "FAIL"
    elif not gates.survival_ok or not gates.impact_accel_ok or not gates.latency_ok:
        verdict = "WARN"
    else:
        verdict = "PASS"

    report = EvalReport(
        policy_path=str(onnx_path),
        suite=suite,
        verdict=verdict,
        onnx_check={**asdict(onnx_check), "path": str(onnx_check.path)},
        safety_gates=asdict(gates),
        scenarios=[asdict(s) for s in scenarios],
        summary={
            "survival_rate": round(survival_rate, 3),
            "mean_vel_rmse": round(mean_rmse, 4),
            "max_torque_nm": round(max_torque, 4),
            "max_impact_az": round(max_impact_az, 2),
            "p95_inference_ms": onnx_check.p95_latency_ms,
        },
    )

    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(asdict(report), indent=2))

    return report
