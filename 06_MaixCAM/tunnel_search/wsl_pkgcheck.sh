#!/usr/bin/env bash
set -e
dist="$1"
d=$(mktemp -d)
cd "$d"
cp "$dist/microduck-desk-sim.zip" "$dist/SHA256SUMS" .
sha256sum -c SHA256SUMS
python3 - <<'PY'
import zipfile
zipfile.ZipFile('microduck-desk-sim.zip').extractall('.')
PY
cd tunnel_search
python3 -m unittest discover -q 2>&1 | tail -3
python3 demo.py --scenario target --out ./run1 >/dev/null && echo "target_ok"
python3 demo.py --scenario absent --out ./run2 >/dev/null && echo "absent_ok"
ls run1
