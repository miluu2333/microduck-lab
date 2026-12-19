#!/usr/bin/env bash
# R1-EVAL-01: angle-group diagnostic for model_4563 (--groups angle, 20 trials,
# seed 1216). New file; diagnostic only, NOT a ladder acceptance run (it does not
# check stand/straight prerequisites). Gate thresholds are NOT changed.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports/eval
export ROLLER_DOMAIN=low
ckpt="logs/rsl_rl/microduck_roller_course/2026-12-15_21-27-58_scale1024-20261215-212738/model_4563.pt"
test -s "$ckpt"
bash run_roller.sh eval "$ckpt" --groups angle \
  --out reports/eval/gate_low_4563_angle.json --trials 20 --seed 1216 \
  > reports/eval/gate_low_4563_angle.log 2>&1
echo "angle gate 4563 done"
