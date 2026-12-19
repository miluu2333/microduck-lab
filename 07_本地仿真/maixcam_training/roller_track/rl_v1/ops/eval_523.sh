#!/usr/bin/env bash
# Low-friction paired screening of the new model against the previous one.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$(cd ../../../.. && pwd)/12_复刻参考/microduck-replica/software/training/src:$(cd ../.. && pwd):$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export MICRODUCK_UNITY_LAP="$(cd ../.. && pwd)/unity_track/unity_track0_lap.npz"
export ROLLER_DOMAIN=low
py="$HOME/venvs/microduck_rl/bin/python"
old="logs/rsl_rl/microduck_roller_course/2026-12-14_20-18-36_scale1024-20261214-201710/model_224.pt"
new="logs/rsl_rl/microduck_roller_course/2026-12-15_15-58-49_scale1024-20261215-155726/model_523.pt"
test -s "$old" && test -s "$new"
"$py" paired.py "$old" "$new" --trials 20 --out reports/low_paired_523.json > reports/low_paired_523.log 2>&1
echo "paired evaluation done"
