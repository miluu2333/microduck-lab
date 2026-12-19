#!/usr/bin/env bash
# Sample the junction gate with 96 envs x 3 seeds (288 trials) for baseline and candidate.
set -euo pipefail
cd -- "$(dirname -- "$0")"
root=logs/rsl_rl/microduck_maixcam_posture
out=turnrate_runs/junction-sample-$(date +%Y%m%d-%H%M%S)
mkdir "$out"
echo "$out"
bash run.sh eval_junction_more.py \
  "$root/2026-12-06_01-37-05_guided_resume/model_239.pt" \
  "$root/2026-12-11_02-53-48_balance3-20261211-025254/model_337.pt" \
  --envs 96 --seeds 9503 9513 9523 --out "$out/junction_more.json" > "$out/eval.log" 2>&1
echo done
