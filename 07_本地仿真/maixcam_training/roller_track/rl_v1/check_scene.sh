#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../../../.. && pwd)/12_复刻参考/microduck-replica/software/training/src:$(cd ../.. && pwd):$PWD"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export MICRODUCK_UNITY_LAP="$(cd ../.. && pwd)/unity_track/unity_track0_lap.npz"
py="$HOME/venvs/microduck_rl/bin/python"
exec 9>"$HOME/.microduck-63a.lock"
flock -w 1200 9
"$py" integrated/smoke_unity.py --steps 40 --envs 8 >reports/scene5.log 2>&1 || { tail -18 reports/scene5.log; exit 1; }
tail -25 reports/scene5.log
