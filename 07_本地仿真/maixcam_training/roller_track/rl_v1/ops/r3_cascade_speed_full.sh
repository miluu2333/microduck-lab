#!/usr/bin/env bash
# R3-EVAL-03 (task-28) full gate ladder for cascade speed-continued checkpoint
# model_298 (cascade 128x200 from model_99).  Diagnostic only: frozen
# guard-aware evaluator, no threshold/code changes, no training, no old-arch
# eval.  New prefix cascade_speed_*; no baseline is overwritten.
#
# Required evaluation env: ROLLER_ARCH=cascade ROLLER_DOMAIN=low STAGE=angle
# ROLLER_VISION=0.
set -euo pipefail
cd "$(dirname "$0")/.."
export ROLLER_ARCH=cascade
export ROLLER_DOMAIN=low
export STAGE=angle
export VISION=0
export ROLLER_VISION=0
PY=${PY:-$HOME/venvs/microduck_rl/bin/python}
[[ -x $PY ]] || { echo "python not found: $PY" >&2; exit 1; }
mkdir -p reports/eval

ckpt="logs/rsl_rl/microduck_roller_course/2026-12-16_02-35-25_cascade-speed-20261216-0237/model_298.pt"
test -s "$ckpt" || { echo "checkpoint missing: $ckpt" >&2; exit 1; }

# frozen guard-aware evaluator preflight (task-25 final: 68dc10fd...)
grep -q 'profile_guard' evaluate_roller.py || { echo "evaluator lacks profile_guard" >&2; exit 1; }
grep -q 'not_verified' evaluate_roller.py || { echo "evaluator lacks not_verified" >&2; exit 1; }
grep -q 'guarded_pass_rate' evaluate_roller.py || { echo "evaluator lacks guarded_pass_rate" >&2; exit 1; }
grep -q 'wz_cmd_at_limit_frac' evaluate_roller.py || { echo "evaluator lacks wz_cmd_at_limit_frac" >&2; exit 1; }

deadline=$((SECONDS + 1800))
while (( SECONDS < deadline )); do
  if ! pgrep -f '[t]rain_roller.py' >/dev/null 2>&1 \
     && ! pgrep -f '[e]valuate_roller.py' >/dev/null 2>&1 \
     && ! pgrep -f '[p]aired.py' >/dev/null 2>&1 \
     && ! pgrep -f '[s]peed_curve_4563.py' >/dev/null 2>&1 \
     && ! pgrep -f '[c]ascade_probe.py' >/dev/null 2>&1; then
    break
  fi
  sleep 5
done
if pgrep -f '[t]rain_roller.py' >/dev/null 2>&1 \
   || pgrep -f '[e]valuate_roller.py' >/dev/null 2>&1; then
  echo "GPU busy; refusing to start full gate" >&2
  exit 1
fi

sha256sum "$ckpt" evaluate_roller.py reports/team/arch/profile_guard.json \
  roller_env.py roller_control.py rewards_inner.py course.json roller_course.py \
  > reports/eval/r3_cascade_speed_full.sha256
echo "=== cascade speed model_298 full gate start $(date -Is) ==="
echo "env: ROLLER_ARCH=$ROLLER_ARCH ROLLER_DOMAIN=$ROLLER_DOMAIN STAGE=$STAGE ROLLER_VISION=$ROLLER_VISION"
cat reports/eval/r3_cascade_speed_full.sha256

bash run_roller.sh eval "$ckpt" \
  --out reports/eval/cascade_speed_model298_full.json --trials 20 --seed 1216 \
  > reports/eval/cascade_speed_model298_full.log 2>&1

echo "=== cascade speed model_298 full gate done $(date -Is) ==="
"$PY" - <<'PY'
import json
r = json.load(open('reports/eval/cascade_speed_model298_full.json', encoding='utf-8'))
assert r['arch'] == 'cascade', r.get('arch')
assert r['profile_guard']['applicable'] is True
print('arch=', r['arch'], 'stopped_at=', r['stopped_at'])
print('not_verified top=', r.get('not_verified'))
for g, v in r['groups'].items():
    if 'pass_rate' in v:
        m = v.get('metrics', {})
        print('GROUP', g, 'pass_rate=', v['pass_rate'], 'falls=', v['falls'],
              'passed=', v['passed'], 'forward_m=', m.get('forward_m'),
              'mean_speed=', m.get('mean_speed'),
              'yaw_rate_err=', m.get('yaw_rate_err'))
    else:
        print('GROUP', g, v)
PY
