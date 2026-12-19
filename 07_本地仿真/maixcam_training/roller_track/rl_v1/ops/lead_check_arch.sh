#!/usr/bin/env bash
# Lead-only CPU check of legacy and cascade configuration.
set -u
cd "$(dirname "$0")/.."
export ROLLER_DOMAIN=low
bash run_roller.sh check > /tmp/check_legacy_lead.log 2>&1
echo "LEGACY_EXIT=$?"
ROLLER_ARCH=cascade bash run_roller.sh check > /tmp/check_cascade_lead.log 2>&1
echo "CASCADE_EXIT=$?"
for f in /tmp/check_legacy_lead.log /tmp/check_cascade_lead.log; do
  echo "==== $f ===="
  grep -E '"arch"|"wmax"|"obs50_clip"|"obs_semantics"|"inner_weights"|"pid"|"rewards"' "$f" | head -20
  tail -n 3 "$f"
done
