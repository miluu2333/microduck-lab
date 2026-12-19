#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; d=${1:?specify completed experiment directory}; export MAIX_REFERENCE_GUIDANCE=1
for ((i=0;i<180;i++)); do test -s "$d/candidate_sim.onnx" && test -s "$d/paired.json" && break; sleep 2; done
test -s "$d/paired.json"
bash run.sh eval_junction.py logs/rsl_rl/microduck_maixcam_posture/2026-12-06_01-37-05_guided_resume/model_239.pt "$(cat "$d/checkpoint.txt")" --out "$d/junction90.json" > "$d/junction.log" 2>&1
