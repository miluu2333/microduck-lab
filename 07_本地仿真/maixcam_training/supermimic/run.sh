#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(cd "$src/../../.." && pwd)
work="$HOME/microduck-supermimic"
mkdir -p "$work"
cd "$work"
if [[ ! -d upstream-supermimic ]]; then git clone https://github.com/HybridRobotics/supermimic.git upstream-supermimic; fi
if [[ ! -d upstream-mjlab ]]; then git clone https://github.com/HybridRobotics/mjlab_research.git upstream-mjlab; fi
git -C upstream-supermimic checkout -q --detach 5fb92297ab4fe3d86629d9f0c635334791bb0d5f
git -C upstream-mjlab checkout -q --detach 379c55e88b1dec73f93943e524a879b2ebbf45c5
# The installed MicroDuck simulator uses 3.12. This one alias is the only 3.13 syntax.
sed -i 's/^type GoalSpec = /GoalSpec = /' upstream-supermimic/src/supermimic/tasks/task_spec.py
# BAM's legacy testbench imports this old name. Training uses derived fields via events.
grep -q '^class RecomputeLevel:' upstream-mjlab/src/mjlab/managers/event_manager.py || sed -i '/^_KIN0_INERT0 = /i class RecomputeLevel:\n  set_const = SetConstGroup.ALL\n' upstream-mjlab/src/mjlab/managers/event_manager.py
# Existing MicroDuck task entry points target a different mjlab release.
sed -i 's/^_import_registered_packages()\r\?$/# Adapter builds its environment directly./' upstream-mjlab/src/mjlab/__init__.py
if [[ ! -d "$work/runtime/mujoco_warp" || ! -d "$work/runtime/rsl_rl" ]]; then
    "$HOME/.local/bin/uv" pip install --target "$work/runtime" --no-deps \
        'mujoco-core[rendering]==4.0.1' 'mujoco-warp==4.0.1' 'warp-lang==1.20.0' \
        'viser==1.1.1' 'mjviser==0.0.17' 'tyro==1.0.17' 'rsl-rl-lib==5.5.2'
fi
export PYTHONPATH="$work/runtime:$work/upstream-supermimic/src:$work/upstream-mjlab/src:$project/12_复刻参考/microduck-replica/software/training/src:$src/.."
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 WANDB_MODE=disabled TORCHDYNAMO_DISABLE=1
exec "$HOME/venvs/microduck_rl/bin/python" "$src/experiment.py" "$@"