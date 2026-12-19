#!/usr/bin/env bash
# WSL launcher for the roller-course task. Everything stays inside rl_v1:
#   logs/    - tensorboard events and params (mlab writes relative to $PWD)
#   runs/    - one dir per launch: train log, checkpoint path, summary
#   reports/ - evaluation JSON
# Serialised on the same lock as every other 6.3A mjlab run on this machine.
set -euo pipefail
cd -- "$(dirname -- "$0")"

app=$(cd ../.. && pwd)               # .../maixcam_training
project=$(cd ../../../.. && pwd)     # .../MicroDuck
src="$project/12_复刻参考/microduck-replica/software/training/src"
export PYTHONPATH="$src:$app:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export WANDB_MODE=disabled           # local logs only, never cloud
PY=${PY:-$HOME/venvs/microduck_rl/bin/python}
[[ -x $PY ]] || { echo "python not found: $PY" >&2; exit 1; }

mkdir -p logs runs reports
exec 9>"$HOME/.microduck-63a.lock"
flock -n 9 || { echo "Another 6.3A run is active" >&2; exit 1; }

cfg() { "$PY" -c "import json,sys;c=json.load(open('course.json'));print($1)"; }
STAGE=${STAGE:-angle}
VISION=${VISION:-0}
export ROLLER_STAGE="$STAGE" ROLLER_VISION="$VISION"

train() {  # train <tag> <envs> <iters> <seed> [extra args...]
  local tag=$1 envs=$2 iters=$3 seed=$4; shift 4
  local out="runs/$tag"
  mkdir -p "$out"
  export ROLLER_RUN="$tag"
  printf '%s\n' "train_roller.py --env.scene.num-envs $envs --agent.max-iterations $iters --agent.seed $seed --agent.run-name $tag $*" > "$out/args.txt"
  "$PY" train_roller.py --env.scene.num-envs "$envs" \
      --agent.max-iterations "$iters" --agent.seed "$seed" \
      --agent.run-name "$tag" "$@" > "$out/train.log" 2>&1 || {
      echo "training failed, tail of $out/train.log:" >&2; tail -n 40 "$out/train.log" >&2; exit 1; }
  local logs=("logs/rsl_rl/microduck_roller_course"/*_"$tag")
  [[ ${#logs[@]} -eq 1 && -d ${logs[0]} ]] || { echo "run dir not found for $tag" >&2; exit 1; }
  local model
  model=$(find "${logs[0]}" -maxdepth 1 -name 'model_*.pt' | sort -V | tail -1)
  [[ -s $model ]] || { echo "no checkpoint written" >&2; exit 1; }
  echo "$model" > "$out/checkpoint.txt"
  "$PY" verify_run.py "$out/checkpoint.txt" --iterations "$iters"
  echo "checkpoint: $model"
  tail -n 3 "$out/train.log"
}

case "${1:-check}" in
  check)
    ROLLER_MODE=check "$PY" train_roller.py ;;
  test)
    "$PY" test_rewards.py -v
    "$PY" test_roller_env.py -v ;;
  smoke)
    # 64 envs x 5 iterations, mixed modes forced to cover both turn directions
    train "smoke-$(date +%Y%m%d-%H%M%S)" \
          "${ENVS:-$(cfg "c['smoke']['envs']")}" \
          "${ITERS:-$(cfg "c['smoke']['iterations']")}" \
          "${SEED:-$(cfg "c['smoke']['seed']")}" ;;
  scale)
    test -s "${RESUME_PATH:?checkpoint required}"
    train "scale${ENVS}-$(date +%Y%m%d-%H%M%S)" "$ENVS" "$ITERS" 1217 \
        --agent.resume True --agent.load-run "$(basename "$(dirname "$RESUME_PATH")")" --agent.load-checkpoint "$(basename "$RESUME_PATH")" ;;
  candidate)
    # only after a smoke run proved losses finite and the checkpoint readable
    ls runs/smoke-*/checkpoint.txt >/dev/null 2>&1 || {
      echo "no smoke checkpoint yet; refusing to start the candidate run" >&2; exit 1; }
    train "candidate-$(date +%Y%m%d-%H%M%S)" \
          "${ENVS:-$(cfg "c['candidate']['envs']")}" \
          "${ITERS:-$(cfg "c['candidate']['iterations']")}" \
          "${SEED:-$(cfg "c['candidate']['seed']")}" ;;
  tiny)
    ckpt=$(cat "$(ls -t runs/smoke-*/checkpoint.txt | head -1)")
    "$PY" evaluate_roller.py "$ckpt" --trials 2 \
        --cells stand,straight5m,step_left_15,step_right_15 \
        --out "reports/tiny-$(date +%Y%m%d-%H%M%S).json" ;;
  verify)
    ckpt=$(cat "$(ls -t runs/*/checkpoint.txt | head -1)")
    "$PY" verify_run.py "$ckpt" ;;
  calib)
    "$PY" calibrate_drive.py ;;
  eval)
    shift
    "$PY" evaluate_roller.py "$@" ;;
  *)
    cat >&2 <<EOF
usage: bash run_roller.sh <command>
  check            print the resolved config without building the sim
  test             test_rewards.py + test_roller_env.py
  smoke            64 env x 5 iters PPO smoke (course.json smoke block)
  candidate        64 env x 50 iters first-stage candidate (needs smoke first)
  tiny             2-trial evaluation of the newest smoke checkpoint
  verify           re-check the newest checkpoint (finite weights, clean log)
  calib            measure drive -> steady speed and write drive_speed_map.json
  eval <ckpt> ..   forward to evaluate_roller.py
environment: STAGE=<course stage> VISION=1 ENVS= ITERS= SEED= PY=
EOF
    exit 2 ;;
esac
