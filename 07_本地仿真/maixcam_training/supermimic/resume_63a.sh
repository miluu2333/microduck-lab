#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
out="$PWD/residual_evaluations/arc63a-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
echo "$out"
bash run.sh train --device cpu --envs 64 --seed 910 --steps 51 --save-every 50 \
  --architecture 6.3A --residual --resume "$PWD/checkpoints/residual_908/00400" \
  > "$out/train.log" 2>&1
snapshot=$(sed -n 's/^\[INFO\] Saved snapshot //p' "$out/train.log" | tail -1)
[[ $snapshot == */snapshots/00050 ]]
cd "$HOME/microduck-supermimic"
cp -r -- "$snapshot" "$out/00050"
cd - >/dev/null
for test in push flat; do
  flags=()
  if [[ $test == push ]]; then flags+=(--push-test); fi
  bash run.sh evaluate --device cpu --envs 6 --seed 1907 "${flags[@]}" \
    --run "$out/00050" --out "$out/$test.json" > "$out/$test.log" 2>&1
done
"$HOME/venvs/microduck_rl/bin/python" compare_63a.py "$out" > "$out/comparison.log"
