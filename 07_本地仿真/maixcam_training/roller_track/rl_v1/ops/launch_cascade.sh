#!/usr/bin/env bash
# R3-ARCH-04: serial launcher for ROLLER_ARCH=cascade smoke / short inner training.
#
#   TAG=cascade-smoke-YYYY...  ENVS=64  ITERS=5   SEED=1217 bash ops/launch_cascade.sh
#   TAG=cascade-inner-YYYY...  ENVS=128 ITERS=100 SEED=1217 bash ops/launch_cascade.sh
#
# Fixed config (not overridable, recorded in the manifest):
#   ROLLER_ARCH=cascade, ROLLER_DOMAIN=low, STAGE=angle, ROLLER_VISION=0,
#   ROLLER_GAIT=v1, ROLLER_ACTION_RATE_WEIGHT=-0.5, from scratch (no resume of
#   any old checkpoint; old obs[50]=heading_error is incompatible with cascade).
# A new cascade-* tag is required; existing runs/logs/manifests are never
# overwritten.  Serialised on ~/.microduck-63a.lock (flock -n); one GPU job only.
set -euo pipefail
cd "$(dirname "$0")/.."

TAG="${TAG:-cascade-smoke-$(date +%Y%m%d-%H%M%S)}"
ENVS="${ENVS:-64}"
ITERS="${ITERS:-5}"
SEED="${SEED:-1217}"
[[ "$TAG" == cascade-* ]] || { echo "TAG must start with cascade- (got '$TAG')" >&2; exit 2; }
case "$TAG" in *[!A-Za-z0-9._-]*) echo "TAG has unsafe characters: '$TAG'" >&2; exit 2;; esac
[[ "$ENVS" =~ ^[0-9]+$ && "$ITERS" =~ ^[0-9]+$ && "$SEED" =~ ^[0-9]+$ ]] || {
  echo "ENVS/ITERS/SEED must be integers (got $ENVS/$ITERS/$SEED)" >&2; exit 2; }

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

# --- cascade config (fixed for this launcher) --------------------------------
export ROLLER_ARCH=cascade
export ROLLER_DOMAIN=low
export STAGE=angle
export ROLLER_STAGE=angle
export ROLLER_VISION=0
export VISION=0
export ROLLER_GAIT=v1
export ROLLER_ACTION_RATE_WEIGHT=-0.5
export ROLLER_RUN="$TAG"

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
     --agent.seed "$SEED" --agent.run-name "$TAG")
printf '%s\n' "${CMD[*]}" > "$ARGS"
echo "$$" > "$PIDFILE"

{
  echo "start=$(date -Iseconds)"
  echo "tag=$TAG"
  echo "cwd=$PWD"
  echo "python=$PY"
  echo "arch=cascade (ROLLER_ARCH=cascade)"
  echo "domain=low (ROLLER_DOMAIN=low)"
  echo "stage=angle (STAGE=angle, ROLLER_STAGE=angle)"
  echo "vision=0 (ROLLER_VISION=0, VISION=0)"
  echo "gait=v1 (ROLLER_GAIT=v1)"
  echo "action_rate_weight=-0.5 (ROLLER_ACTION_RATE_WEIGHT=-0.5)"
  echo "envs=$ENVS"
  echo "iters=$ITERS"
  echo "seed=$SEED"
  echo "run_name=$TAG"
  echo "resume=none (from scratch; no --agent.resume / no load-run / no old checkpoint)"
  echo "teacher_init=RollerRunner auto ONNX teacher at iter 0 (existing behavior; same as old smoke; not an old roller checkpoint)"
  echo "obs50_semantics=clip(wz_cmd,+/-0.6) rad/s left positive (cascade); old heading_error +/-0.5 rad not used"
  echo "lock=$HOME/.microduck-63a.lock (flock -n, held for the whole run)"
  echo "gpu=serial single job; CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  echo "cmd=${CMD[*]}"
  echo "args=$ARGS"
  echo "log=$LOG"
  echo "pid_file=$PIDFILE"
  echo "log_dir=logs/rsl_rl/microduck_roller_course/*_${TAG}"
  echo "hardware_approved=false"
  echo "note=R3-ARCH-04 cascade smoke/short inner training only; no gate/eval, no old-architecture run"
} | tee "$MANIFEST"

set +e
"${CMD[@]}" > "$LOG" 2>&1
RC=$?
set -e

{
  echo "end=$(date -Iseconds)"
  echo "exit=$RC"
} | tee -a "$MANIFEST"

LOGDIR=$(find logs/rsl_rl/microduck_roller_course -maxdepth 1 -type d -name "*_${TAG}" 2>/dev/null | sort -V | tail -1 || true)
MODEL=""
if [[ -n "${LOGDIR:-}" ]]; then
  MODEL=$(find "$LOGDIR" -maxdepth 1 -name 'model_*.pt' -printf '%f\n' 2>/dev/null | sort -V | tail -1 || true)
fi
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
