#!/usr/bin/env bash
# WSL: serialize the two incompatible mjlab runtimes on memory-limited machines.
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec 9>"$HOME/.microduck-63a.lock"
flock -n 9 || { echo "Another 6.3A run is active" >&2; exit 1; }
unset MAIX_REFERENCE_GUIDANCE

gait() {
  local root=logs/rsl_rl/microduck_maixcam_gait63a
  local parent=pla_gait_87_sim.pt
  local name="gait63a-$(date +%Y%m%d-%H%M%S)"
  local out="turnrate_runs/$name"
  echo "558c45c3c917bfa0f40d0364292e324b8d00647aef68e37d444aa3bc238593a6  $parent" | sha256sum -c -
  mkdir -p "$root/parent87"
  if [[ ! -e $root/parent87/model_87.pt ]]; then cp "$parent" "$root/parent87/model_87.pt"; fi
  cmp "$parent" "$root/parent87/model_87.pt"
  mkdir "$out"
  echo "$out"
  bash run.sh train_gait_63a.py MicroDuck-Gait-6.3A --env.scene.num-envs "${ENVS:-96}" \
    --agent.max-iterations "${ITERS:-10}" --agent.run-name "$name" \
    --agent.resume True --agent.load-run parent87 --agent.load-checkpoint model_87.pt \
    > "$out/train.log" 2>&1
  local runs=("$root"/*_"$name")
  [[ ${#runs[@]} -eq 1 && -d ${runs[0]} ]]
  local model
  model=$(find "${runs[0]}" -maxdepth 1 -name 'model_*.pt' | sort -V | tail -1)
  [[ -s $model ]]
  echo "$model" > "$out/checkpoint.txt"
  bash run.sh evaluate_mobility.py "$parent" "$model" --seed 903 --trials "${TRIALS:-8}" \
    --out "$out/gait.json" > "$out/eval.log" 2>&1
}

case "${1:-check}" in
  check) bash run.sh test_rewards_63a.py -v ;;
  gait) gait ;;
  posture) bash resume_63a.sh ;;
  mimic) bash supermimic/resume_63a.sh ;;
  all) bash run.sh test_rewards_63a.py -v; gait; bash resume_63a.sh; bash supermimic/resume_63a.sh ;;
  *) echo "Usage: bash run_63a.sh [check|gait|posture|mimic|all]" >&2; exit 2 ;;
esac
