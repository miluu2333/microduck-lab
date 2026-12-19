#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export MAIX_REFERENCE_GUIDANCE=1
root=logs/rsl_rl/microduck_maixcam_posture
resume=2026-12-11_02-53-48_balance3-20261211-025254
parent="$root/$resume/model_337.pt"
baseline="$root/2026-12-06_01-37-05_guided_resume/model_239.pt"
[[ -s $parent && -s $baseline ]]
name="posture63a-$(date +%Y%m%d-%H%M%S)"
out="turnrate_runs/$name"
mkdir "$out"
echo "$out"
bash run.sh train_63a.py MicroDuck-Posture-6.3A --env.scene.num-envs "${ENVS:-96}" \
  --agent.max-iterations "${ITERS:-10}" --agent.run-name "$name" \
  --agent.resume True --agent.load-run "$resume" --agent.load-checkpoint model_337.pt \
  > "$out/train.log" 2>&1
shopt -s nullglob
runs=("$root"/*_"$name"); [[ ${#runs[@]} -eq 1 ]]
model=$(find "${runs[0]}" -maxdepth 1 -name 'model_*.pt' | sort -V | tail -1)
[[ -s $model ]]
printf '%s\n' "$model" > "$out/checkpoint.txt"
bash run.sh evaluate.py "$baseline" "$parent" "$model" --seed 9203 \
  --out "$out/all.json" --export "$out/candidate_sim.onnx" > "$out/eval.log" 2>&1
bash run.sh eval_junction.py "$baseline" "$parent" "$model" \
  --out "$out/all_junction.json" > "$out/junction.log" 2>&1
bash run.sh compare_63a.py "$out" > "$out/decision.log" 2>&1
