#!/usr/bin/env bash
# Continue the best balanced candidate (squat 11/12, turn error 47°) for 40 more
# iterations with the same rewards, then evaluate against the model_239 baseline.
set -euo pipefail
cd -- "$(dirname -- "$0")"
baseline=2026-12-06_01-37-05_guided_resume
resume=2026-12-11_02-42-31_balance2-20261211-024135
root=logs/rsl_rl/microduck_maixcam_posture
export MAIX_REFERENCE_GUIDANCE=1
out="turnrate_runs/balance3-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
echo "$out"
name="${out##*/}"
opts=(--env.scene.num-envs "${ENVS:-96}" --agent.max-iterations "${ITERS:-40}" --agent.run-name "$name")
bash run.sh train_turn_balance_v2.py MicroDuck-TurnBalance-V2 "${opts[@]}" \
  --agent.resume True --agent.load-run "$resume" --agent.load-checkpoint model_298.pt > "$out/train.log" 2>&1
shopt -s nullglob
runs=("$root"/*_"$name"); [[ ${#runs[@]} -eq 1 ]]
model=$(find "${runs[0]}" -maxdepth 1 -name 'model_*.pt' | sort -V | tail -1)
printf '%s\n' "$model" > "$out/checkpoint.txt"
bash run.sh evaluate.py "$root/$baseline/model_239.pt" "$model" --seed 9203 \
  --out "$out/paired.json" --export "$out/candidate_sim.onnx" > "$out/eval.log" 2>&1
bash run.sh eval_junction.py "$root/$baseline/model_239.pt" "$model" \
  --out "$out/junction90.json" > "$out/junction.log" 2>&1
bash run.sh summarize_turnrate.py "$out" > "$out/decision.log" 2>&1
