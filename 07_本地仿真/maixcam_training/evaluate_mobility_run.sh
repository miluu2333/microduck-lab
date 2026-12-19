#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
phase=${1:-gait}
read -r work < mobility-workdir.txt
models="$work/logs/rsl_rl/microduck_maixcam_pla_$phase"
run=$(find "$models" -mindepth 1 -maxdepth 1 -type d | sort | tail -1)
mapfile -t trained < <(find "$run" -maxdepth 1 -type f -name 'model_*.pt' | sort -V)
test "${#trained[@]}" -gt 0
if [[ $phase == gait ]]; then
  baseline=../../06_MaixCAM/device/microduck_app/velstand.onnx
  flags=()
else
  baseline=guided_239_sim.onnx
  flags=(--jump)
fi
# Include the early checkpoint and final snapshot so performance regressions
# cannot be hidden by a single run's aggregate return.
if [[ ${#trained[@]} -gt 3 ]]; then
  trained=("${trained[1]}" "${trained[${#trained[@]}/2]}" "${trained[-1]}")
fi
bash run.sh evaluate_mobility.py "$baseline" "${trained[@]}" "${flags[@]}" \
  --trials "${2:-8}" --out "mobility-$phase.json" --export "mobility_${phase}_candidate_sim.onnx" > "mobility-$phase.log" 2>&1
