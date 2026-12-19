#!/usr/bin/env bash
# 在 WSL2 里构建 microduck（Rust）。官方仓库本身是 Linux/RK3566 目标，
# 在 Windows 上直接 cargo build 会因为 evdev/gstreamer/alsa 等 Linux 依赖失败。
# 用法：bash wsl_rust_check.sh check -p kinematics
#       bash wsl_rust_check.sh build --release -p robotctl
set -euo pipefail

export PATH="$HOME/.cargo/bin:$PATH"
# GitHub 直连被墙，git 依赖走加速镜像
export CARGO_NET_GIT_FETCH_WITH_CLI=true
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0="url.https://ghfast.top/https://github.com/.insteadOf"
export GIT_CONFIG_VALUE_0="https://github.com/"

cd "/mnt/d/资料/MicroDuck/01_官方仓库/microduck"
exec cargo \
  --config 'source.crates-io.replace-with="rsproxy-sparse"' \
  --config 'source.rsproxy-sparse.registry="sparse+https://rsproxy.cn/index/"' \
  "$@"
