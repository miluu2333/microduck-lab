#!/usr/bin/env bash
# Launch the next 1024-env PPO stage in the background from the latest solid
# roller checkpoint. Keeps the GPU busy and records the exact DR/stage settings.
set -euo pipefail
cd "$(dirname "$0")/.."

TS=$(date +%Y%m%d-%H%M%S)
LOG="reports/scale300-$TS.log"
MANIFEST="runs/scale300-$TS.launch.txt"
PIDFILE="runs/scale300-$TS.pid"

export ROLLER_DOMAIN="${ROLLER_DOMAIN:-low}"
export STAGE="${STAGE:-angle}"
export ROLLER_GAIT="${ROLLER_GAIT:-v1}"
export ROLLER_ACTION_RATE_WEIGHT="${ROLLER_ACTION_RATE_WEIGHT:-}"
export ENVS="${ENVS:-1024}"
export ITERS="${ITERS:-300}"
export RESUME_PATH="${RESUME_PATH:-$PWD/logs/rsl_rl/microduck_roller_course/2026-12-14_20-18-36_scale1024-20261214-201710/model_224.pt}"

[[ -s "$RESUME_PATH" ]] || { echo "missing resume checkpoint: $RESUME_PATH" >&2; exit 1; }

{
  echo "start=$(date -Iseconds)"
  echo "cwd=$PWD"
  echo "ROLLER_DOMAIN=$ROLLER_DOMAIN STAGE=$STAGE ROLLER_GAIT=$ROLLER_GAIT ROLLER_ACTION_RATE_WEIGHT=$ROLLER_ACTION_RATE_WEIGHT ENVS=$ENVS ITERS=$ITERS"
  echo "RESUME_PATH=$RESUME_PATH"
  echo "log=$LOG"
} | tee "$MANIFEST"

nohup env ROLLER_DOMAIN="$ROLLER_DOMAIN" STAGE="$STAGE" ROLLER_GAIT="$ROLLER_GAIT" ROLLER_ACTION_RATE_WEIGHT="$ROLLER_ACTION_RATE_WEIGHT" ENVS="$ENVS" ITERS="$ITERS" RESUME_PATH="$RESUME_PATH" \
    bash run_roller.sh scale > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
echo "pid=$(cat "$PIDFILE")"
echo "manifest=$MANIFEST"
