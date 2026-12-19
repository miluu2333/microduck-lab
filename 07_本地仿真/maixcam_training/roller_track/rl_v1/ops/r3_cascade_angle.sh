#!/usr/bin/env bash
# R3-EVAL-02 (task-26) angle-group diagnostic for cascade model_99 using the
# task-25 guard-aware evaluator.  MUST only be run after task-25 has landed:
# raw 14-cell results and guarded 13-cell diagnostics are reported separately;
# cascade's sine_15 is marked not_verified (D1 profile guard, wmax=0.6).
# Output prefix cascade_* (new files); no baseline is overwritten.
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

ckpt="logs/rsl_rl/microduck_roller_course/2026-12-16_01-44-16_cascade-inner-20261216-0152/model_99.pt"
test -s "$ckpt" || { echo "checkpoint missing: $ckpt" >&2; exit 1; }
test -s reports/team/arch/profile_guard.json || { echo "profile_guard.json missing" >&2; exit 1; }

# guard-aware evaluator preflight (task-25 fields must exist before we run)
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
  echo "GPU busy; refusing to start angle diagnostic" >&2
  exit 1
fi

sha256sum "$ckpt" evaluate_roller.py reports/team/arch/profile_guard.json \
  roller_env.py roller_control.py rewards_inner.py course.json roller_course.py \
  > reports/eval/r3_cascade_angle.sha256
echo "=== cascade model_99 angle diagnostic start $(date -Is) ==="
echo "env: ROLLER_ARCH=$ROLLER_ARCH ROLLER_DOMAIN=$ROLLER_DOMAIN STAGE=$STAGE ROLLER_VISION=$ROLLER_VISION"
cat reports/eval/r3_cascade_angle.sha256

bash run_roller.sh eval "$ckpt" --groups angle \
  --out reports/eval/cascade_model99_angle.json --trials 20 --seed 1216 \
  > reports/eval/cascade_model99_angle.log 2>&1

echo "=== cascade model_99 angle diagnostic done $(date -Is) ==="
"$PY" - <<'PY'
import json
r = json.load(open('reports/eval/cascade_model99_angle.json', encoding='utf-8'))
assert r['arch'] == 'cascade', r.get('arch')
pg = r['profile_guard']
assert pg['applicable'] is True and pg['available'] is True
assert 'sine_15' in pg['not_verified_cells'], pg['not_verified_cells']
print('arch=', r['arch'], 'stopped_at=', r['stopped_at'])
print('profile_guard not_verified_cells=', pg['not_verified_cells'])
g = r['groups']['angle']
print('angle raw pass_rate=', g['pass_rate'], 'falls=', g['falls'], 'passed=', g['passed'],
      'not_verified_cells=', g.get('not_verified_cells'),
      'guarded_cells=', g.get('guarded_cells'),
      'guarded_pass_rate=', g.get('guarded_pass_rate'),
      'guarded_passed=', g.get('guarded_passed'))
sine = [c for c in r['cells'] if c['cell'] == 'sine_15'][0]
print('sine_15 not_verified=', sine['not_verified'], 'guard=', sine['guard'])
print('sample yaw_rate_err=', [ (c['cell'], (c['summary'].get('yaw_rate_err') or {}).get('mean')) for c in r['cells'][:3] ])
PY
