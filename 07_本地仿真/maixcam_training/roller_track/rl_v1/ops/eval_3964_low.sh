#!/usr/bin/env bash
# Low-friction A/B: model_3365 -> model_3964 (fourth 600-iter continuation).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$(cd ../../../.. && pwd)/12_复刻参考/microduck-replica/software/training/src:$(cd ../.. && pwd):$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export MICRODUCK_UNITY_LAP="$(cd ../.. && pwd)/unity_track/unity_track0_lap.npz"
export ROLLER_DOMAIN=low
py="$HOME/venvs/microduck_rl/bin/python"
m3365="logs/rsl_rl/microduck_roller_course/2026-12-15_20-05-23_scale1024-20261215-200504/model_3365.pt"
m3964="logs/rsl_rl/microduck_roller_course/2026-12-15_20-51-44_scale1024-20261215-205121/model_3964.pt"
test -s "$m3365" && test -s "$m3964"
"$py" paired.py "$m3365" "$m3964" --trials 20 --out reports/low_paired_3964.json > reports/low_paired_3964.log 2>&1
echo "paired 3964 evaluation done"
