#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
work=$(cat mobility-workdir.txt)
checkpoint=$(find "$work/logs/rsl_rl/microduck_maixcam_unity_track0" -path '*_corrected/model_34.pt' | sort | tail -1)
test -n "$checkpoint"
cp "$checkpoint" track0_34_corrected_sim.pt
bash run.sh evaluate_unity_track.py track0_34_corrected_sim.pt --trials 3 --out unity_track/track0_corrected_candidate.json --export unity_track/track0_34_corrected_candidate_sim.onnx "$@" > unity-track-corrected-eval.log 2>&1
