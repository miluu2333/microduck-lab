#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../../../.. && pwd)/12_复刻参考/microduck-replica/software/training/src:$(cd ../.. && pwd):$PWD"
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 WANDB_MODE=disabled ROLLER_DOMAIN=low
export ROLLER_PARENT="$(cat runs/candidate-20261214-193728/checkpoint.txt)"
py="$HOME/venvs/microduck_rl/bin/python"
flock -n "$HOME/.microduck-63a.lock" "$py" check_low.py >reports/low_check.log 2>&1
STAGE=angle ENVS=64 ITERS=5 SEED=1216 bash run_roller.sh smoke >reports/low_smoke.log 2>&1
STAGE=angle ENVS=128 ITERS=180 SEED=1217 bash run_roller.sh candidate >reports/low_candidate.log 2>&1
