#!/usr/bin/env bash
# One more short continuation of the best candidate (balance3/model_337): it passes
# stand/left/right/squat 12/12, turn error 67.8°, drift 5.95 cm, junction 23/24.
# Only the junction gate (needs 24/24) is still open.
set -euo pipefail
cd -- "$(dirname -- "$0")"
baseline=2026-12-06_01-37-05_guided_resume
resume=2026-12-11_02-53-48_balance3-20261211-025254
root=logs/rsl_rl/microduck_maixcam_posture
export MAIX_REFERENCE_GUIDANCE=1
out="turnrate_runs/balance4-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
echo "$out"
name="${out##*/}"
opts=(--env.scene.num-envs "${ENVS:-96}" --agent.max-iterations "${ITERS:-25}" --agent.run-name "$name")
bash run.sh train_turn_balance_v2.py MicroDuck-TurnBalance-V2 "${opts[@]}" \
  --agent.resume True --agent.load-run "$resume" --agent.load-checkpoint model_337.pt > "$out/train.log" 2>&1
shopt -s nullglob
runs=("$root"/*_"$name"); [[ ${#runs[@]} -eq 1 ]]
model=$(find "${runs[0]}" -maxdepth 1 -name 'model_*.pt' | sort -V | tail -1)
printf '%s\n' "$model" > "$out/checkpoint.txt"
bash run.sh evaluate.py "$root/$baseline/model_239.pt" "$model" --seed 9203 \
  --out "$out/paired.json" --export "$out/candidate_sim.onnx" > "$out/eval.log" 2>&1
bash run.sh eval_junction.py "$root/$baseline/model_239.pt" "$model" \
  --out "$out/junction90.json" > "$out/junction.log" 2>&1
bash run.sh summarize_turnrate.py "$out" > "$out/decision.log" 2>&1
