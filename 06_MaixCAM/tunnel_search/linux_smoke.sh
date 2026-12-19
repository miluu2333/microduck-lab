#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:-$here/dist}"
sha256sum -c SHA256SUMS
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
python3 -m zipfile -e microduck-desk-sim.zip "$scratch"
cd "$scratch/tunnel_search"
python3 -m unittest -q
if [[ -f scenarios_check.py ]]; then
    python3 scenarios_check.py --out "$scratch/matrix"
else
    python3 demo.py --scenario target --out "$scratch/target"
fi
