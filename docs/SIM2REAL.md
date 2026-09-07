# Sim2real from margot-duck

This lab (microduck_local) is the prototyping loop: minutes-long feedback on reward design, curricula, and tricks on Mac/CPU MuJoCo. It keeps the same 61-obs / 14-action / 50 Hz deployment contract as the official stack, but it runs only a subset of domain randomization. Do not ship local-only policies straight to hardware.

The sim2real recipe lives upstream:

- pollen-robotics/microduck_rl — GPU training (MuJoCo Warp + mjlab + PPO), BAM actuators, DR, backlash
- Playbook: AGENTS.md on develop in that repo
- Runtime / robot software: pollen-robotics/microduck

## Upstream invariants (do not break)

Pulled from microduck_rl AGENTS.md — the ones that matter most when porting a behavior invented here:

1. **61D actor obs, shared family-wide** so policies hot-swap in the runtime: 48 proprioception + 13D command block [twist(3), head_pose(4), body_pose(6)], in that order. Unused command slots are zero-padded (keep the obs term, sample tiny ranges) — never delete a slot.
2. **Obs normalizer is ON → bake it into ONNX.** Use the official scripts/export.py (or this lab's export-walk). In-sim play hides a missing normalizer; hardware does not. Never hand-convert a checkpoint.
3. **Smoke before long runs.** In microduck_rl: train with 64 envs and 5 iterations first. Catches most config errors cheaply. Same discipline here: pytest + a short train before multi-million-step runs.
4. **BAM actuators + non-accumulating DR** on the official stack; joint layout and passive_* naming conventions matter for rewards/obs selectors.
5. **Policies unfiltered** in training (no unmatched action EMA vs runtime).

## Suggested port path

1. Get the behavior solid in microduck_local (tests green, eval/video look right, ONNX export works).
2. Pick the closest microduck_rl task template (velocity / standup / sitstand / roulade / …) and port reward terms + curricula into an mjlab cfg.
3. Smoke → train on GPU → scripts/export.py → scripts/infer_policy.py.
4. Publish / load via the microduck runtime (robotctl) when the robot is here.

See also root README section Sim2real, honestly and docs/CHECKLIST.md.

Links:
- https://github.com/pollen-robotics/microduck_rl/blob/develop/AGENTS.md
- https://github.com/pollen-robotics/microduck
