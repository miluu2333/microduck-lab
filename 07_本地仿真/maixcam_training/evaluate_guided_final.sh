#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
run=logs/rsl_rl/microduck_maixcam_posture/2026-12-06_01-37-05_guided_resume
for ((i=0; i<230; i++)); do
  if test -s "$run/model_239.pt"; then break; fi
  sleep 4
done
bash run.sh evaluate.py "$run/model_125.pt" "$run/model_175.pt" "$run/model_239.pt" \
  --out eval_guided_final.json --export guided_239_sim.onnx --trajectory guided_239.npy > eval_guided_final.log 2>&1
