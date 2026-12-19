#!/usr/bin/env bash
# Low-friction paired screening: model_822, model_1120, model_971 (speed stage).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$(cd ../../../.. && pwd)/12_复刻参考/microduck-replica/software/training/src:$(cd ../.. && pwd):$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export MICRODUCK_UNITY_LAP="$(cd ../.. && pwd)/unity_track/unity_track0_lap.npz"
export ROLLER_DOMAIN=low
py="$HOME/venvs/microduck_rl/bin/python"
m822="logs/rsl_rl/microduck_roller_course/2026-12-15_16-38-56_scale1024-20261215-163837/model_822.pt"
m1120="logs/rsl_rl/microduck_roller_course/2026-12-15_17-10-29_scale1024-20261215-171007/model_1120.pt"
m971="logs/rsl_rl/microduck_roller_course/2026-12-15_17-21-38_scale1024-20261215-172114/model_971.pt"
test -s "$m822" && test -s "$m1120" && test -s "$m971"
"$py" paired.py "$m822" "$m1120" "$m971" --trials 20 --out reports/low_paired_speed971.json > reports/low_paired_speed971.log 2>&1
echo "paired evaluation done"
