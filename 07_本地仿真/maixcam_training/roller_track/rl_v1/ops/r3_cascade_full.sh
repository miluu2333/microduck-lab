#!/usr/bin/env bash
# R3-EVAL-02 (task-26) full gate ladder for the cascade short-train checkpoint
# model_99.  Diagnostic only: no thresholds changed, no training, no old-arch
# eval.  Output prefix cascade_* (new files); baselines are never overwritten.
#
# Required evaluation env (task-26): ROLLER_ARCH=cascade ROLLER_DOMAIN=low
# STAGE=angle ROLLER_VISION=0.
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

# guard-aware evaluator preflight (task-25 fields must exist before we run)
grep -q 'profile_guard' evaluate_roller.py || { echo "evaluator lacks profile_guard" >&2; exit 1; }
grep -q 'not_verified' evaluate_roller.py || { echo "evaluator lacks not_verified" >&2; exit 1; }
grep -q 'wz_cmd_at_limit_frac' evaluate_roller.py || { echo "evaluator lacks wz_cmd_at_limit_frac" >&2; exit 1; }

# wait until no GPU job is running (strictly serial, single job)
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
  > reports/eval/r3_cascade_full.sha256
echo "=== cascade model_99 full gate start $(date -Is) ==="
echo "env: ROLLER_ARCH=$ROLLER_ARCH ROLLER_DOMAIN=$ROLLER_DOMAIN STAGE=$STAGE ROLLER_VISION=$ROLLER_VISION"
cat reports/eval/r3_cascade_full.sha256

bash run_roller.sh eval "$ckpt" \
  --out reports/eval/cascade_model99_full.json --trials 20 --seed 1216 \
  > reports/eval/cascade_model99_full.log 2>&1

echo "=== cascade model_99 full gate done $(date -Is) ==="
"$PY" - <<'PY'
import json
r = json.load(open('reports/eval/cascade_model99_full.json', encoding='utf-8'))
assert r['arch'] == 'cascade', r.get('arch')
assert r['profile_guard']['applicable'] is True
print('arch=', r['arch'], 'stopped_at=', r['stopped_at'])
for g, v in r['groups'].items():
    if 'pass_rate' in v:
        print('GROUP', g, 'pass_rate=', v['pass_rate'], 'falls=', v['falls'],
              'passed=', v['passed'], 'guarded_pass_rate=', v.get('guarded_pass_rate'))
    else:
        print('GROUP', g, v)
PY
