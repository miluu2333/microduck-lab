#!/usr/bin/env bash
# Read-only diagnostic: show the running cascade eval process env and log tail.
cd "$(dirname "$0")/.."
date -Is
pgrep -af '[e]valuate_roller.py' || echo NO_EVAL
pid=$(pgrep -f '[e]valuate_roller.py' | head -1 || true)
if [ -n "${pid:-}" ]; then
  echo "--- env of eval pid $pid ---"
  tr '\0' '\n' < "/proc/$pid/environ" \
    | grep -E 'ROLLER_ARCH|ROLLER_DOMAIN|ROLLER_STAGE|ROLLER_VISION|^STAGE=|^VISION=' || true
fi
echo '--- log size ---'
ls -l reports/eval/cascade_model99_full.log reports/eval/cascade_model99_angle.log 2>/dev/null || true
echo '--- full log group/cell lines so far ---'
grep -E '^GROUP |^stand \{|^straight5m \{|^speed03 \{|^step_|^reverse_|^ramp_|^sine_|^s_curve_|^NEW_METRICS' \
  reports/eval/cascade_model99_full.log 2>/dev/null | cut -c1-160 || true
