#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
bash run.sh evaluate_mobility.py ../../06_MaixCAM/device/microduck_app/velstand.onnx --trials 2 --out mobility-baseline-smoke.json > mobility-eval-smoke.log 2>&1
