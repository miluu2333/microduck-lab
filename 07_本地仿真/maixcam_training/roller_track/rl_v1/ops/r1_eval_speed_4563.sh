#!/usr/bin/env bash
# R1-EVAL-01 + R1-SPEED-01 serial GPU chain for model_4563.
#
# 1) Wait until no train_roller.py / evaluate_roller.py / paired.py /
#    speed_curve_4563.py process is running (the old 600-iter run
#    runs/scale1024-20261215-234656 must finish first; NO concurrent GPU).
# 2) Full default gate ladder -> reports/eval/gate_low_4563_full.{json,log}
#    (expected: stand/straight pass, speed03 fails -> stopped_at=speed;
#     angle/track are skipped_prereq and are NOT measured by this run).
# 3) angle-group diagnostic -> reports/eval/gate_low_4563_angle.{json,log}
#    (--groups angle, 20 trials, seed 1216; diagnostic, not a ladder).
# 4) steady-speed curve -> reports/team/speed/speed_curve_4563.{json,log}
#    (drive 0.45/0.50/0.55/0.60, 20 trials, 10 s, 3 s tail).
#
# Gate thresholds / course.json / drive_speed_map.json are NOT written.
# Existing gate_low_4563_speed*, low_paired_4563*, runs/* are NOT touched.
set -euo pipefail
cd "$(dirname "$0")/.."
chain_log=reports/eval/r1_4563_chain.log
mkdir -p reports/eval reports/team/speed
exec > >(tee -a "$chain_log") 2>&1
echo "=== R1 chain start $(date -Is) ==="

ckpt="logs/rsl_rl/microduck_roller_course/2026-12-15_21-27-58_scale1024-20261215-212738/model_4563.pt"
test -s "$ckpt"
sha256sum "$ckpt" course.json evaluate_roller.py roller_env.py roller_course.py \
  > reports/eval/r1_4563_chain.sha256
cat reports/eval/r1_4563_chain.sha256

wait_quiet() {
  local deadline=$((SECONDS + 2400))
  while (( SECONDS < deadline )); do
    if ! pgrep -f '[t]rain_roller.py' >/dev/null 2>&1 \
       && ! pgrep -f '[e]valuate_roller.py' >/dev/null 2>&1 \
       && ! pgrep -f '[p]aired.py' >/dev/null 2>&1 \
       && ! pgrep -f '[s]peed_curve_4563.py' >/dev/null 2>&1; then
      return 0
    fi
    sleep 10
  done
  echo "TIMEOUT waiting for GPU to be quiet" >&2
  return 1
}

echo "--- waiting for GPU to be quiet $(date -Is) ---"
wait_quiet
echo "--- GPU quiet at $(date -Is), remaining GPU procs: ---"
pgrep -af '[t]rain_roller.py|[e]valuate_roller.py|[p]aired.py|[s]peed_curve_4563.py' || echo NONE

echo "=== [1/3] full gate $(date -Is) ==="
bash ops/gate_full_4563.sh
echo "=== [1/3] full gate done $(date -Is) ==="

echo "=== [2/3] angle diagnostic $(date -Is) ==="
bash ops/gate_angle_4563.sh
echo "=== [2/3] angle diagnostic done $(date -Is) ==="

echo "=== [3/3] speed curve $(date -Is) ==="
wait_quiet
bash ops/speed_curve_4563.sh
echo "=== [3/3] speed curve done $(date -Is) ==="

echo "=== post-run process check $(date -Is) ==="
pgrep -af '[t]rain_roller.py|[e]valuate_roller.py|[p]aired.py|[s]peed_curve_4563.py' || echo NONE
echo "=== R1 chain end $(date -Is) ==="
