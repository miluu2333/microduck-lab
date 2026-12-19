#!/usr/bin/env bash
# R1-EVAL-01: full default gate ladder for model_4563 (new file; does NOT touch
# the existing gate_low_4563_speed* files). Expected: stand/straight pass, then
# speed03 fails at 0.2346 < 0.28 and the ladder stops at "speed"; angle/track are
# then skipped_prereq by design (angle is run separately as a diagnostic).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports/eval
export ROLLER_DOMAIN=low
ckpt="logs/rsl_rl/microduck_roller_course/2026-12-15_21-27-58_scale1024-20261215-212738/model_4563.pt"
test -s "$ckpt"
bash run_roller.sh eval "$ckpt" \
  --out reports/eval/gate_low_4563_full.json --trials 20 --seed 1216 \
  > reports/eval/gate_low_4563_full.log 2>&1
echo "full gate 4563 done"
