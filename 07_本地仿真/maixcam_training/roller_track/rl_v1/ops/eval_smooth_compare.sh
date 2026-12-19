#!/usr/bin/env bash
# Smooth-friction paired screening across low/angle, smooth/speed and low/speed checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$(cd ../../../.. && pwd)/12_复刻参考/microduck-replica/software/training/src:$(cd ../.. && pwd):$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export MICRODUCK_UNITY_LAP="$(cd ../.. && pwd)/unity_track/unity_track0_lap.npz"
export ROLLER_DOMAIN=smooth
py="$HOME/venvs/microduck_rl/bin/python"
m822="logs/rsl_rl/microduck_roller_course/2026-12-15_16-38-56_scale1024-20261215-163837/model_822.pt"
m971s="logs/rsl_rl/microduck_roller_course/2026-12-15_16-59-27_scale1024-20261215-165904/model_971.pt"
m971l="logs/rsl_rl/microduck_roller_course/2026-12-15_17-21-38_scale1024-20261215-172114/model_971.pt"
test -s "$m822" && test -s "$m971s" && test -s "$m971l"
"$py" paired.py "$m822" "$m971s" "$m971l" --trials 20 --out reports/smooth_paired_compare.json > reports/smooth_paired_compare.log 2>&1
echo "smooth paired evaluation done"
