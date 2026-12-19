#!/usr/bin/env bash
# Render the newest turning candidate (balance3 / model_337) from its own evaluation trajectory.
set -euo pipefail
cd -- "$(dirname -- "$0")"
run=logs/rsl_rl/microduck_maixcam_posture/2026-12-11_02-53-48_balance3-20261211-025254
out=turnrate_runs/balance3-20261211-025254
bash run.sh evaluate.py "$run/model_337.pt" \
  --out "$out/eval_render.json" --export "$out/render_check.onnx" \
  --trajectory "$out/trajectory.npy" > "$out/eval_render.log" 2>&1
bash run.sh render.py "$out/trajectory.npy" "$out/balance3_337.mp4" > "$out/render.log" 2>&1
ls -l "$out/balance3_337.mp4"
