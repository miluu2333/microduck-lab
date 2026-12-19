#!/usr/bin/env bash
# Short resume run with gait-breakdown metrics; diagnostic only, not a candidate.
set -euo pipefail
cd "$(dirname "$0")/.."
export ROLLER_DOMAIN=low
export STAGE="${STAGE:-angle}"
export ENVS="${ENVS:-128}"
export ITERS="${ITERS:-15}"
export RESUME_PATH="${RESUME_PATH:-logs/rsl_rl/microduck_roller_course/2026-12-15_15-58-49_scale1024-20261215-155726/model_523.pt}"
bash run_roller.sh scale
