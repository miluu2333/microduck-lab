#!/usr/bin/env bash
# Full course.json gate evaluation for the current best low-friction checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports/eval
export ROLLER_DOMAIN=low
ckpt=$(cat runs/scale1024-20261215-200504/checkpoint.txt)
test -s "$ckpt"
bash run_roller.sh eval "$ckpt" --out reports/eval/gate_low_3365.json --trials 20 --seed 1216 > reports/eval/gate_low_3365.log 2>&1
echo "gate 3365 done"
