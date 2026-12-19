#!/usr/bin/env bash
# R1-SPEED-01: steady-state speed curve for model_4563 at drive 0.45/0.50/0.55/0.60.
# Diagnostic only; writes reports/team/speed/speed_curve_4563.{json,log}.
# NEVER writes drive_speed_map.json. Takes the same 6.3A lock as every GPU job.
set -euo pipefail
cd "$(dirname "$0")/.."
app=$(cd ../.. && pwd)
project=$(cd ../../../.. && pwd)
src="$project/12_复刻参考/microduck-replica/software/training/src"
export PYTHONPATH="$src:$app:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export WANDB_MODE=disabled
export ROLLER_DOMAIN=low
PY=${PY:-$HOME/venvs/microduck_rl/bin/python}
[[ -x $PY ]] || { echo "python not found: $PY" >&2; exit 1; }
exec 9>"$HOME/.microduck-63a.lock"
flock -n 9 || { echo "Another 6.3A run is active" >&2; exit 1; }
if pgrep -f "train_roller.py" >/dev/null 2>&1; then
  echo "train_roller.py is still running; refusing to start GPU eval" >&2
  exit 1
fi
mkdir -p reports/team/speed
ckpt="logs/rsl_rl/microduck_roller_course/2026-12-15_21-27-58_scale1024-20261215-212738/model_4563.pt"
test -s "$ckpt"
"$PY" ops/speed_curve_4563.py --checkpoint "$ckpt" \
  --out reports/team/speed/speed_curve_4563.json \
  --drives 0.45,0.50,0.55,0.60 --trials 20 --seed 1216 --horizon 10 --tail 3 \
  2>&1 | tee reports/team/speed/speed_curve_4563.log
echo "speed curve 4563 done"
