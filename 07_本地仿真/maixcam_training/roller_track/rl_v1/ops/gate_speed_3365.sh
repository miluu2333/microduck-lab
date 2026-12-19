#!/usr/bin/env bash
# Speed-group gate for model_3365 (after fixing the evaluator syntax bugs).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports/eval
export ROLLER_DOMAIN=low
ckpt=$(cat runs/scale1024-20261215-200504/checkpoint.txt)
test -s "$ckpt"
bash run_roller.sh eval "$ckpt" --groups speed --out reports/eval/gate_low_3365_speed.json --trials 20 --seed 1216 > reports/eval/gate_low_3365_speed.log 2>&1
echo "speed gate 3365 done"
