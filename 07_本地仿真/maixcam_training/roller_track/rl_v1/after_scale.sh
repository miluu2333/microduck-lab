#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../../../.. && pwd)/12_复刻参考/microduck-replica/software/training/src:$(cd ../.. && pwd):$PWD"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export MICRODUCK_UNITY_LAP="$(cd ../.. && pwd)/unity_track/unity_track0_lap.npz"
py="$HOME/venvs/microduck_rl/bin/python"
exec 9>"$HOME/.microduck-63a.lock"
flock -w 1200 9
run=runs/scale1024-20261214-201710
model=$(cat "$run/checkpoint.txt")
test -s "$model"
"$py" integrated/smoke_unity.py --steps 40 --envs 8 > reports/scene3.log 2>&1 || tail -16 reports/scene3.log
ROLLER_DOMAIN=low "$py" paired.py "$(cat runs/candidate-20261214-193728/checkpoint.txt)" "$model" --trials 20 --out reports/low_paired.json >reports/low_paired.log 2>&1
