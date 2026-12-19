#!/usr/bin/env bash
# R3-ARCH-05: bounded speed-focused cascade continuation (resume model_99 -> STAGE=speed).
#
#   TAG=cascade-speed-YYYY... ENVS=128 ITERS=200 SEED=1217 bash ops/launch_cascade_speed.sh
#
# Fixed config (not overridable, recorded in the manifest):
#   ROLLER_ARCH=cascade, ROLLER_DOMAIN=low, STAGE=speed, ROLLER_VISION=0,
#   ROLLER_GAIT=v1, ROLLER_ACTION_RATE_WEIGHT=-0.5, seed 1217, 128 env, 200 iter.
# Resume: from RESUME_PATH (default: cascade-inner-20261216-0152/model_99.pt) via
#   --agent.resume True --agent.load-run <old run dir> --agent.load-checkpoint <ckpt>.
# The old run/checkpoint are read-only inputs; the new run gets a cascade-speed-*
# tag/log dir and never overwrites an existing run/manifest/log.
# --agent.max-iterations is ADDITIONAL iterations on top of the checkpoint's
# iteration (old case: model_224 + 300 -> model_523); the actual first/last
# iteration is parsed back from train.log and written to the manifest.
# Serialised on ~/.microduck-63a.lock (flock -n); refuses if the GPU is busy.
set -euo pipefail
cd "$(dirname "$0")/.."

TAG="${TAG:-cascade-speed-$(date +%Y%m%d-%H%M%S)}"
ENVS="${ENVS:-128}"
ITERS="${ITERS:-200}"
SEED="${SEED:-1217}"
RESUME_PATH="${RESUME_PATH:-$PWD/logs/rsl_rl/microduck_roller_course/2026-12-16_01-44-16_cascade-inner-20261216-0152/model_99.pt}"
[[ "$TAG" == cascade-speed-* ]] || { echo "TAG must start with cascade-speed- (got '$TAG')" >&2; exit 2; }
case "$TAG" in *[!A-Za-z0-9._-]*) echo "TAG has unsafe characters: '$TAG'" >&2; exit 2;; esac
[[ "$ENVS" =~ ^[0-9]+$ && "$ITERS" =~ ^[0-9]+$ && "$SEED" =~ ^[0-9]+$ ]] || {
  echo "ENVS/ITERS/SEED must be integers (got $ENVS/$ITERS/$SEED)" >&2; exit 2; }
[[ -s "$RESUME_PATH" ]] || { echo "missing resume checkpoint: $RESUME_PATH" >&2; exit 1; }
RESUME_DIR=$(dirname "$RESUME_PATH")
LOAD_RUN=$(basename "$RESUME_DIR")
LOAD_CKPT=$(basename "$RESUME_PATH")
case "$RESUME_PATH" in
  */logs/rsl_rl/microduck_roller_course/*/model_*.pt) ;;
  *) echo "RESUME_PATH must be under logs/rsl_rl/microduck_roller_course/<run>/model_*.pt: $RESUME_PATH" >&2; exit 2;;
esac
case "$LOAD_RUN" in
  *cascade*) ;;
  *) echo "refusing to resume from a non-cascade run dir: $LOAD_RUN" >&2; exit 2;;
esac

app=$(cd ../.. && pwd)                 # .../maixcam_training
project=$(cd ../../../.. && pwd)       # .../MicroDuck
src="$project/12_复刻参考/microduck-replica/software/training/src"
export PYTHONPATH="$src:$app:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export WANDB_MODE=disabled             # local logs only, no external endpoints
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PY="${PY:-$HOME/venvs/microduck_rl/bin/python}"
[[ -x "$PY" ]] || { echo "python not found: $PY" >&2; exit 1; }

# --- fixed cascade speed-continuation config ---------------------------------
export ROLLER_ARCH=cascade
export ROLLER_DOMAIN=low
export STAGE=speed
export ROLLER_STAGE=speed
export ROLLER_VISION=0
export VISION=0
export ROLLER_GAIT=v1
export ROLLER_ACTION_RATE_WEIGHT=-0.5
export ROLLER_RUN="$TAG"

RESUME_ITER=$("$PY" -c "import torch,sys; d=torch.load(sys.argv[1], map_location='cpu', weights_only=False); print(int(d.get('iter', -1)))" "$RESUME_PATH" 2>/dev/null || echo -1)
EXPECTED_LAST=$((RESUME_ITER + ITERS - 1))
EXPECTED_FINAL_CKPT="model_${EXPECTED_LAST}.pt"

RUNDIR="runs/${TAG}"
LOG="${RUNDIR}/train.log"
ARGS="${RUNDIR}/args.txt"
MANIFEST="runs/${TAG}.launch.txt"
PIDFILE="runs/${TAG}.pid"

# --- serial lock: held for the whole training process ------------------------
mkdir -p "$HOME"
exec 9>"$HOME/.microduck-63a.lock"
flock -n 9 || { echo "Another 6.3A run is active (lock $HOME/.microduck-63a.lock)" >&2; exit 1; }

if command -v nvidia-smi >/dev/null 2>&1; then
  BUSY=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -v '^$' || true)
  if [[ -n "${BUSY:-}" ]]; then
    echo "GPU already has compute processes (${BUSY//$'\n'/ }); refusing to start a second job" >&2
    exit 1
  fi
fi

# --- never overwrite an existing run/log/manifest ----------------------------
if [[ -e "$RUNDIR" || -e "$MANIFEST" ]]; then
  echo "refusing to overwrite existing $RUNDIR or $MANIFEST" >&2; exit 1
fi
if compgen -G "logs/rsl_rl/microduck_roller_course/*_${TAG}" > /dev/null; then
  echo "a training log dir already exists for tag $TAG" >&2; exit 1
fi
mkdir -p logs runs reports "$RUNDIR"

CMD=("$PY" train_roller.py --env.scene.num-envs "$ENVS" --agent.max-iterations "$ITERS" \
     --agent.seed "$SEED" --agent.run-name "$TAG" \
     --agent.resume True --agent.load-run "$LOAD_RUN" --agent.load-checkpoint "$LOAD_CKPT")
printf '%s\n' "${CMD[*]}" > "$ARGS"
echo "$$" > "$PIDFILE"

{
  echo "start=$(date -Iseconds)"
  echo "tag=$TAG"
  echo "cwd=$PWD"
  echo "python=$PY"
  echo "arch=cascade (ROLLER_ARCH=cascade)"
  echo "domain=low (ROLLER_DOMAIN=low)"
  echo "stage=speed (STAGE=speed, ROLLER_STAGE=speed)"
  echo "vision=0 (ROLLER_VISION=0, VISION=0)"
  echo "gait=v1 (ROLLER_GAIT=v1)"
  echo "action_rate_weight=-0.5 (ROLLER_ACTION_RATE_WEIGHT=-0.5)"
  echo "envs=$ENVS"
  echo "iters=$ITERS (requested additional iterations; --agent.max-iterations)"
  echo "seed=$SEED"
  echo "run_name=$TAG"
  echo "resume_path=$RESUME_PATH"
  echo "load_run=$LOAD_RUN"
  echo "load_checkpoint=$LOAD_CKPT"
  echo "resume_from=model_99-like cascade checkpoint (old obs[50]=heading_error checkpoints NOT used)"
  echo "resume_iter=$RESUME_ITER"
  echo "iter_semantics=max_iterations is additional to resume_iter: expect first iteration=$RESUME_ITER, last=$EXPECTED_LAST, final checkpoint=$EXPECTED_FINAL_CKPT; actual first/last parsed from train.log below"
  echo "teacher_init=skipped when a checkpoint is loaded (resume)"
  echo "obs50_semantics=clip(wz_cmd,+/-0.6) rad/s left positive (cascade)"
  echo "lock=$HOME/.microduck-63a.lock (flock -n, held for the whole run)"
  echo "gpu=serial single job; CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  echo "cmd=${CMD[*]}"
  echo "args=$ARGS"
  echo "log=$LOG"
  echo "pid_file=$PIDFILE"
  echo "log_dir=logs/rsl_rl/microduck_roller_course/*_${TAG}"
  echo "hardware_approved=false"
  echo "note=R3-ARCH-05 bounded speed-focused cascade continuation; no gate/eval here; no old-architecture training"
} | tee "$MANIFEST"

set +e
"${CMD[@]}" > "$LOG" 2>&1
RC=$?
set -e

LOGDIR=$(find logs/rsl_rl/microduck_roller_course -maxdepth 1 -type d -name "*_${TAG}" 2>/dev/null | sort -V | tail -1 || true)
MODEL=""
if [[ -n "${LOGDIR:-}" ]]; then
  MODEL=$(find "$LOGDIR" -maxdepth 1 -name 'model_*.pt' -printf '%f\n' 2>/dev/null | sort -V | tail -1 || true)
fi
FIRST_ITER=""; LAST_ITER=""; N_ITERS=""
if [[ -s "$LOG" ]]; then
  ITER_NUMS=$(grep -a -oE 'Learning iteration [0-9]+' "$LOG" | awk '{print $3}' || true)
  if [[ -n "${ITER_NUMS:-}" ]]; then
    FIRST_ITER=$(printf '%s\n' "$ITER_NUMS" | head -1)
    LAST_ITER=$(printf '%s\n' "$ITER_NUMS" | tail -1)
    N_ITERS=$(printf '%s\n' "$ITER_NUMS" | sort -n | uniq | wc -l | tr -d ' ')
  fi
fi

{
  echo "end=$(date -Iseconds)"
  echo "exit=$RC"
  echo "start_iter=${FIRST_ITER:-NONE}"
  echo "end_iter=${LAST_ITER:-NONE}"
  echo "iterations_run=${N_ITERS:-0}"
  echo "expected_first_iter=$RESUME_ITER"
  echo "expected_last_iter=$EXPECTED_LAST"
  if [[ -n "${LAST_ITER:-}" && "$LAST_ITER" =~ ^[0-9]+$ ]]; then
    if [[ "$LAST_ITER" -eq "$EXPECTED_LAST" ]]; then
      echo "iter_semantics_check=OK (last_iter == resume_iter + max_iterations - 1)"
    else
      echo "iter_semantics_check=MISMATCH (last_iter=$LAST_ITER, expected=$EXPECTED_LAST)"
    fi
  else
    echo "iter_semantics_check=UNKNOWN (no Learning iteration lines parsed)"
  fi
} | tee -a "$MANIFEST"

if [[ -n "${MODEL:-}" ]]; then
  echo "$LOGDIR/$MODEL" > "$RUNDIR/checkpoint.txt"
  echo "log_dir=$LOGDIR" | tee -a "$MANIFEST"
  echo "checkpoint=$LOGDIR/$MODEL" | tee -a "$MANIFEST"
else
  echo "checkpoint=NONE" | tee -a "$MANIFEST"
fi

if [[ "$RC" -ne 0 ]]; then
  echo "training failed (exit $RC); tail of $LOG:" >&2
  tail -n 40 "$LOG" >&2
  exit "$RC"
fi
if [[ -z "${MODEL:-}" ]]; then
  echo "WARNING: training exited 0 but no model_*.pt was found for tag $TAG" >&2
  exit 3
fi
echo "done: log=$LOG checkpoint=$LOGDIR/$MODEL manifest=$MANIFEST"
