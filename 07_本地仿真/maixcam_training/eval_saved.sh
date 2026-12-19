#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; d=${1:?pass experiment directory}; export MAIX_REFERENCE_GUIDANCE=1
model=$(cat "$d/checkpoint.txt"); test -s "$model"
bash run.sh evaluate.py logs/rsl_rl/microduck_maixcam_posture/2026-12-06_01-37-05_guided_resume/model_239.pt "$model" --seed 9203 --out "$d/paired.json" --export "$d/candidate_sim.onnx" > "$d/eval.log" 2>&1