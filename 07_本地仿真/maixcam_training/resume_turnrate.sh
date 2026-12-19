#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
base=2026-12-06_01-37-05_guided_resume
root=logs/rsl_rl/microduck_maixcam_posture
export MAIX_REFERENCE_GUIDANCE=1
out="turnrate_runs/$(date +%Y%m%d-%H%M%S)"; mkdir -p "$out"
name="turnrate_${out##*/}"
echo "$out"
bash run.sh train_turnrate.py MicroDuck-TurnRate-V1 --env.scene.num-envs 128 --agent.max-iterations 32 --agent.run-name "$name" --agent.resume True --agent.load-run "$base" --agent.load-checkpoint model_239.pt > "$out/train.log" 2>&1
shopt -s nullglob
runs=("$root"/*_"$name"); [[ ${#runs[@]} -eq 1 ]]
model=$(find "${runs[0]}" -maxdepth 1 -name 'model_*.pt' | sort -V | tail -1); test -s "$model"
printf '%s\n' "$model" > "$out/checkpoint.txt"
bash run.sh evaluate.py "$root/$base/model_239.pt" "$model" --seed 9203 --out "$out/paired.json" --export "$out/candidate_sim.onnx" > "$out/eval.log" 2>&1
