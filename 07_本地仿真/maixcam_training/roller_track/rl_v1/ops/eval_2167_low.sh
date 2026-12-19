#!/usr/bin/env bash
# Low-friction A/B: model_1568 -> model_2167 (600-iter continuation, action-rate -0.5).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$(cd ../../../.. && pwd)/12_复刻参考/microduck-replica/software/training/src:$(cd ../.. && pwd):$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export MICRODUCK_UNITY_LAP="$(cd ../.. && pwd)/unity_track/unity_track0_lap.npz"
export ROLLER_DOMAIN=low
py="$HOME/venvs/microduck_rl/bin/python"
m1568="logs/rsl_rl/microduck_roller_course/2026-12-15_18-44-24_scale1024-20261215-184401/model_1568.pt"
m2167="logs/rsl_rl/microduck_roller_course/2026-12-15_18-58-05_scale1024-20261215-185743/model_2167.pt"
test -s "$m1568" && test -s "$m2167"
"$py" paired.py "$m1568" "$m2167" --trials 20 --out reports/low_paired_2167.json > reports/low_paired_2167.log 2>&1
echo "paired 2167 evaluation done"
