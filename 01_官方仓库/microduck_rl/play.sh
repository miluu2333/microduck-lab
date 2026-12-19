#!/usr/bin/env bash
# 在 WSL2 里跑 mjlab play（viser 网页查看器，浏览器开 http://localhost:8080）。
# 用法：bash play.sh Mjlab-Velocity-Flat-MicroDuck --wandb-run-path <entity/project/run_id>
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/microduck_rl}"

cd "$(dirname "$0")"
exec uv run play "$@"
