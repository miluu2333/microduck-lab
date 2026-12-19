#!/usr/bin/env bash
# 在 WSL2 (Ubuntu-22.04) 里跑 MicroDuck RL 训练。
# 用法：bash train.sh Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096
# 说明：venv 在 ext4（~/venvs/microduck_rl），仓库留在 /mnt/d。
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/microduck_rl}"

cd "$(dirname "$0")"
exec uv run train "$@"
