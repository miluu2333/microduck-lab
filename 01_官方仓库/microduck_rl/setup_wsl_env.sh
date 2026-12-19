#!/usr/bin/env bash
# MicroDuck RL 训练环境（WSL2 / Linux + NVIDIA GPU）
# 用法：bash setup_wsl_env.sh
# 说明：venv 放在 ext4（默认 ~/venvs/microduck_rl），仓库本身留在 /mnt/d，
#       避免 9p 文件系统拖慢 torch 导入与 checkpoint 写入。
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/microduck_rl}"
export UV_HTTP_TIMEOUT=600
export UV_LINK_MODE=copy

# GitHub 直连被墙（clone/fetch 会超时）。把 git 的 github URL 重写到加速镜像；
# 已有可用代理或能直连时，用 GITHUB_MIRROR= bash setup_wsl_env.sh 关掉。
GITHUB_MIRROR="${GITHUB_MIRROR-https://ghfast.top}"
if [ -n "$GITHUB_MIRROR" ]; then
  export GIT_CONFIG_COUNT=1
  export GIT_CONFIG_KEY_0="url.$GITHUB_MIRROR/https://github.com/.insteadOf"
  export GIT_CONFIG_VALUE_0="https://github.com/"
fi

cd "$(dirname "$0")"
echo "[1/2] uv sync -> $UV_PROJECT_ENVIRONMENT"
uv sync
echo "[2/2] 版本自检"
uv run python - <<'PY'
import torch, mujoco, warp
print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
print("mujoco", mujoco.__version__)
print("warp", warp.__version__)
PY
echo "OK"
