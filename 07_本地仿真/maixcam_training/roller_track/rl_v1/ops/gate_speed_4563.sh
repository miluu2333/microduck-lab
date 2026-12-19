#!/usr/bin/env bash
# Speed-group gate for model_4563 (best low-friction checkpoint so far).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports/eval
export ROLLER_DOMAIN=low
ckpt="logs/rsl_rl/microduck_roller_course/2026-12-15_21-27-58_scale1024-20261215-212738/model_4563.pt"
test -s "$ckpt"
bash run_roller.sh eval "$ckpt" --groups speed --out reports/eval/gate_low_4563_speed.json --trials 20 --seed 1216 > reports/eval/gate_low_4563_speed.log 2>&1
echo "speed gate 4563 done"
