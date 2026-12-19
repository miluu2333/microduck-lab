#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>"$HOME/.microduck-63a.lock"
flock -w 1800 9
export PYTHONPATH="$(cd ../../../.. && pwd)/12_复刻参考/microduck-replica/software/training/src:$(cd ../.. && pwd):$PWD"
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
py="$HOME/venvs/microduck_rl/bin/python"
run=$1
"$py" verify_run.py "$run/checkpoint.txt" --iterations 100
"$py" paired.py "$(cat "$run/checkpoint.txt")" --out "reports/paired-$(basename "$run").json" --trials 20
