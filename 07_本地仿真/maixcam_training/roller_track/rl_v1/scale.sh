#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c reports/scale_parent.sha256
export RESUME_PATH="$(cat reports/scale_parent.txt)"
if [[ -f /proc/444/cmdline ]]; then
    [[ "$(readlink -f /proc/444/cwd)" == "$PWD" ]] || exit 25
    mapfile -d '' -t cmd </proc/444/cmdline
    [[ "${cmd[*]}" = "$HOME/venvs/microduck_rl/bin/python train_roller.py --env.scene.num-envs 128 --agent.max-iterations 180 --agent.seed 1217 --agent.run-name candidate-20261214-200003" ]] || exit 26
    kill -INT 444
    for _ in {1..60};do [[ -e /proc/444 ]] || break; sleep 1;done
    [[ ! -e /proc/444 ]] || exit 27
fi
export ROLLER_DOMAIN=low STAGE=angle OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 ROLLER_SAVE=10
for n in 1024 512 256; do
    echo "$(date -Iseconds) start $n from $RESUME_PATH"
    if ENVS=$n ITERS=100 bash run_roller.sh scale >"reports/scale$n.log" 2>&1; then echo "Verified $n";exit 0; else code=$?;fi
    tail -12 "reports/scale$n.log"
    if ! grep -qiE 'out of memory|allocat.*failed|CUDA_ERROR_OUT_OF_MEMORY|Killed' "reports/scale$n.log" && [[ $code != 137 ]];then exit "$code"; fi
done
exit 1
