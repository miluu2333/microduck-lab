#!/usr/bin/env bash
# Low-friction A/B: model_2167 -> model_2766 (second 600-iter continuation).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$(cd ../../../.. && pwd)/12_复刻参考/microduck-replica/software/training/src:$(cd ../.. && pwd):$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export MICRODUCK_UNITY_LAP="$(cd ../.. && pwd)/unity_track/unity_track0_lap.npz"
export ROLLER_DOMAIN=low
py="$HOME/venvs/microduck_rl/bin/python"
m2167="logs/rsl_rl/microduck_roller_course/2026-12-15_18-58-05_scale1024-20261215-185743/model_2167.pt"
m2766="logs/rsl_rl/microduck_roller_course/2026-12-15_19-33-46_scale1024-20261215-193328/model_2766.pt"
test -s "$m2167" && test -s "$m2766"
"$py" paired.py "$m2167" "$m2766" --trials 20 --out reports/low_paired_2766.json > reports/low_paired_2766.log 2>&1
echo "paired 2766 evaluation done"
