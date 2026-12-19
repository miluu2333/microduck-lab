#!/usr/bin/env bash
# Low-friction A/B: model_971 (gait v1) vs model_1120 (gait v2, 150 iters).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$(cd ../../../.. && pwd)/12_复刻参考/microduck-replica/software/training/src:$(cd ../.. && pwd):$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export MICRODUCK_UNITY_LAP="$(cd ../.. && pwd)/unity_track/unity_track0_lap.npz"
export ROLLER_DOMAIN=low
py="$HOME/venvs/microduck_rl/bin/python"
m971="logs/rsl_rl/microduck_roller_course/2026-12-15_17-21-38_scale1024-20261215-172114/model_971.pt"
m1120="logs/rsl_rl/microduck_roller_course/2026-12-15_17-40-29_scale1024-20261215-174012/model_1120.pt"
test -s "$m971" && test -s "$m1120"
"$py" paired.py "$m971" "$m1120" --trials 20 --out reports/low_paired_v2.json > reports/low_paired_v2.log 2>&1
echo "paired v2 evaluation done"
