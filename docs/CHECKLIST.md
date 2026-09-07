# margot-duck checklist
Personal lab path from Mac/CPU prototype to GPU sim2real to robot.
## Setup
- [ ] Clone radfordben/margot-duck and run scripts/setup.sh
- [ ] Confirm side checkouts
- [ ] Sync deps in microduck_local and duck-viewer

## Smoke / tests
- [ ] Run the microduck_local test suite
- [ ] Optional: start lab + viewer and confirm a shipped policy walks

## Train walk (local CPU)

- [ ] Train a first-gait walk run on CPU
- [ ] Watch reward / episode length; render a rollout

## Export ONNX
- [ ] Export walk ONNX with obs normalizer baked in
- [ ] Never hand someone a raw SB3 checkpoint for deployment

## Eval

- [ ] Eval the exported ONNX
- [ ] Render a rollout and read the contact sheet / video

## Later: GPU retrain (sim2real)

- [ ] Port env / reward design into microduck_rl (see SIM2REAL.md)
- [ ] Smoke with 64 envs / 5 iters before long runs
- [ ] Full GPU train and export (bakes normalizer)
- [ ] Rehearse with infer_policy

## Robot arrival

- [ ] Publish or copy ONNX + manifest per microduck policy contract
- [ ] Load via runtime (robotctl) against the shared 61-obs contract
- [ ] Start with walk / stand; only then try tricks

## Before Christmas reminder

Prototype here -> GPU retrain in microduck_rl -> deploy when hardware arrives.
