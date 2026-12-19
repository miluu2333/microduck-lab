#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root=logs/rsl_rl/microduck_maixcam_posture
out=turnrate_runs/yaw-step-$(date +%Y%m%d-%H%M%S)
mkdir "$out"
echo "$out"
bash run.sh eval_yaw_step.py \
  "$root/2026-12-06_01-37-05_guided_resume/model_239.pt" \
  "$root/2026-12-11_02-53-48_balance3-20261211-025254/model_337.pt" \
  --envs 32 --out "$out/yaw_step.json" > "$out/eval.log" 2>&1
tail -30 "$out/eval.log"
