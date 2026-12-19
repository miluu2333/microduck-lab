#!/usr/bin/env bash
# Low-friction A/B: action-rate run 1120 -> 300-iter continuation 1419.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$(cd ../../../.. && pwd)/12_复刻参考/microduck-replica/software/training/src:$(cd ../.. && pwd):$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export MICRODUCK_UNITY_LAP="$(cd ../.. && pwd)/unity_track/unity_track0_lap.npz"
export ROLLER_DOMAIN=low
py="$HOME/venvs/microduck_rl/bin/python"
m1120="logs/rsl_rl/microduck_roller_course/2026-12-15_17-52-01_scale1024-20261215-175142/model_1120.pt"
m1419="logs/rsl_rl/microduck_roller_course/2026-12-15_18-02-44_scale1024-20261215-180221/model_1419.pt"
test -s "$m1120" && test -s "$m1419"
"$py" paired.py "$m1120" "$m1419" --trials 20 --out reports/low_paired_1419.json > reports/low_paired_1419.log 2>&1
echo "paired 1419 evaluation done"
