#!/usr/bin/env bash
# Lead-only CPU regression run for cascade modules.
set +e
cd "$(dirname "$0")/.."
CUDA_VISIBLE_DEVICES='' "$HOME/venvs/microduck_rl/bin/python" -m unittest \
  test_roller_arch test_roller_control test_rewards_inner test_rewards > /tmp/lead_tests.log 2>&1
rc=$?
tail -n 6 /tmp/lead_tests.log
echo "LEAD_TEST_EXIT=$rc"
exit "$rc"
