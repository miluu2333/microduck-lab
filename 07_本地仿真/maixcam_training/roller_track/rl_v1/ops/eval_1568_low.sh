#!/usr/bin/env bash
# Low-friction A/B: model_1419 (action-rate -1.0) vs model_1568 (action-rate -0.5).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$(cd ../../../.. && pwd)/12_复刻参考/microduck-replica/software/training/src:$(cd ../.. && pwd):$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export MICRODUCK_UNITY_LAP="$(cd ../.. && pwd)/unity_track/unity_track0_lap.npz"
export ROLLER_DOMAIN=low
py="$HOME/venvs/microduck_rl/bin/python"
m1419="logs/rsl_rl/microduck_roller_course/2026-12-15_18-02-44_scale1024-20261215-180221/model_1419.pt"
m1568="logs/rsl_rl/microduck_roller_course/2026-12-15_18-44-24_scale1024-20261215-184401/model_1568.pt"
test -s "$m1419" && test -s "$m1568"
"$py" paired.py "$m1419" "$m1568" --trials 20 --out reports/low_paired_1568.json > reports/low_paired_1568.log 2>&1
echo "paired 1568 evaluation done"
