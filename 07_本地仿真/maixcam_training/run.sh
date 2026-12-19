#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
project=$(cd ../.. && pwd)
export PYTHONPATH="$project/12_复刻参考/microduck-replica/software/training/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
exec "$HOME/venvs/microduck_rl/bin/python" "$@"
