#!/usr/bin/env bash
set -euo pipefail
VENV=/home/USER/venvs/microduck_rl/lib/python3.12/site-packages
echo "=== train.py load/resume refs ==="
grep -nE 'load_run|load_checkpoint|resume|load\(' "$VENV/mjlab/scripts/train.py" | head -80 || true
echo "=== rl runner load refs ==="
grep -rnE 'def load|load_checkpoint|load_run|resume|_checkpoint_loaded' "$VENV/mjlab/rl" "$VENV/rsl_rl/runners" | head -120 || true
echo "=== error_vel_xy refs ==="
grep -rn 'error_vel_xy' "$VENV/mjlab" "$VENV/rsl_rl" "/mnt/d/资料/MicroDuck/12_复刻参考/microduck-replica/software/training/src" 2>/dev/null | head -30 || true
