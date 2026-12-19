#!/usr/bin/env bash
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
export ENVS="${ENVS:-96}"
export ITERS="${ITERS:-300}"
echo "start $(date -u +%FT%TZ) envs=$ENVS iters=$ITERS"
bash resume_turn_stable.sh
echo "done $(date -u +%FT%TZ) rc=$?"
