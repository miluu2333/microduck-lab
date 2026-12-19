#!/usr/bin/env bash
# Snapshot of the background roller training job (read-only).
set -uo pipefail
cd "$(dirname "$0")/.."
echo "time=$(date '+%F %T')"
if pgrep -f 'python train_roller.py' >/dev/null; then
  echo "train=RUNNING pid=$(pgrep -f 'python train_roller.py' | tr '\n' ' ')"
else
  echo "train=NOT_RUNNING"
fi
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader | sed 's/^/gpu=/'
latest=$(ls -dt runs/scale* 2>/dev/null | head -1 || true)
echo "latest_run=${latest:-none}"
if [ -n "${latest:-}" ] && [ -s "$latest/train.log" ]; then
  log="$latest/train.log"
  iter=$(grep -a 'Learning iteration' "$log" | tail -1 | sed -E 's/.*Learning iteration ([0-9]+\/[0-9]+).*/\1/')
  eta=$(grep -a 'ETA:' "$log" | tail -1 | sed -E 's/.*ETA: //')
  rew=$(grep -a 'Mean reward:' "$log" | tail -1 | sed -E 's/.*Mean reward: //')
  err=$(grep -a 'error_vel_xy' "$log" | tail -1 | sed -E 's/.*error_vel_xy: //')
  fall=$(grep -a 'roller_fall' "$log" | tail -1 | sed -E 's/.*roller_fall: //')
  echo "iter=$iter eta=$eta reward=$rew err_xy=$err fall=$fall"
fi
if [ -n "${latest:-}" ] && [ -s "$latest/checkpoint.txt" ]; then
  echo "checkpoint=$(cat "$latest/checkpoint.txt")"
else
  echo "checkpoint=(not written yet)"
fi
