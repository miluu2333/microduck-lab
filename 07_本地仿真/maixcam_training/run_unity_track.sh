#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
src=$PWD
project=$(cd ../.. && pwd)
export PYTHONPATH="$project/12_复刻参考/microduck-replica/software/training/src:$src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
work=$(cat mobility-workdir.txt)
run=$(find "$work/logs/rsl_rl/microduck_maixcam_pla_gait" -name model_87.pt -print -quit)
test -n "$run"
cp "$run" "$src/pla_gait_87_sim.pt"
jump=$(find "$work/logs/rsl_rl/microduck_maixcam_pla_jump" -name model_71.pt -print -quit)
if [[ -n "$jump" ]]; then cp "$jump" "$src/pla_jump_71_sim.pt"; fi
export MICRODUCK_TRACK_INIT="$src/pla_gait_87_sim.pt"
cd "$work"
"$HOME/venvs/microduck_rl/bin/python" "$src/train_unity_track.py" Mjlab-MicroDuck-MaixCAM-Unity-Track0 --agent.run-name "${3:-corrected}" --env.scene.num-envs "${2:-64}" --agent.max-iterations "${1:-5}" > "$src/unity-track-${3:-corrected}-training.log" 2>&1
