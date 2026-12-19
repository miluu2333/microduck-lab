#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(cd "$src/../.." && pwd)
export PYTHONPATH="$project/12_复刻参考/microduck-replica/software/training/src:$src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
work=$(mktemp -d "$HOME/microduck-pla.XXXXXX")
printf '%s\n' "$work" > "$src/mobility-workdir.txt"
cd "$work"
python="$HOME/venvs/microduck_rl/bin/python"
"$python" "$src/train_mobility.py" Mjlab-MicroDuck-MaixCAM-PLA-Gait --env.scene.num-envs 256 --agent.max-iterations "${1:-120}" > "$src/gait-training.log" 2>&1
"$python" "$src/train_mobility.py" Mjlab-MicroDuck-MaixCAM-PLA-Jump --env.scene.num-envs 192 --agent.max-iterations "${2:-100}" > "$src/jump-training.log" 2>&1
