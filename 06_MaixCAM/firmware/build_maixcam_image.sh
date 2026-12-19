#!/usr/bin/env bash
# =============================================================================
# 构建可烧录的 MaixCAM Pro 系统镜像
#
# 两步：
#   1) LicheeRV-Nano-Build 出基础镜像（SG2002 / C906，buildroot）
#   2) MaixPy 的 gen_os.sh 把基础镜像 + MaixPy whl + builtin_files 打成 MaixCAM 镜像
#
# 为什么不能只做第 1 步：基础镜像直接烧进 MaixCAM 会烧屏（官方明确警告）。
#
# 用法（在 Linux / WSL / Git Bash + Docker Desktop 里跑）：
#   ./build_maixcam_image.sh prepare      # 拉源码 + 工具链 + Docker 镜像
#   ./build_maixcam_image.sh base         # 编基础镜像（3–6 h，首次）
#   ./build_maixcam_image.sh maixpy       # 打成 MaixCAM 镜像（需要 MaixPy whl）
#   ./build_maixcam_image.sh all
#
# 环境变量：
#   WORKDIR      默认 ./_build            所有源码与产物
#   DEVICE       默认 maixcam-pro         gen_os.sh 的最后一个参数
#   MAIXPY_WHL   已下载的 MaixPy whl 路径（不填则提示你去 releases 下）
#   BUILTIN_DIR  已解压的 builtin_files 目录
#   SKIP_APPS    1 = 跳过编译内置应用（快），0 = 编（默认 0）
# =============================================================================
set -euo pipefail

WORKDIR="${WORKDIR:-$(pwd)/_build}"
DEVICE="${DEVICE:-maixcam-pro}"
SKIP_APPS="${SKIP_APPS:-0}"
NRB_DIR="$WORKDIR/LicheeRV-Nano-Build"
MAIXPY_DIR="$WORKDIR/MaixPy"
IMG_BUILDER="${IMG_BUILDER:-licheerv-build}"

log()  { printf '\033[36m[%s]\033[0m %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '\033[33m[WARN]\033[0m %s\n' "$*"; }
die()  { printf '\033[31m[FAIL]\033[0m %s\n' "$*" >&2; exit 1; }

check_env() {
  command -v docker >/dev/null || die "没有 docker"
  docker info >/dev/null 2>&1 || die "Docker 守护进程没起来：先启动 Docker Desktop"
  [ "$(basename "$SHELL")" = "zsh" ] && warn "官方要求用 bash，zsh 会有编译脚本兼容问题"
  df -h "$WORKDIR" 2>/dev/null | tail -1 | awk '{print "可用空间: "$4}' || true
}

cmd_prepare() {
  mkdir -p "$WORKDIR"
  if [ ! -d "$NRB_DIR" ]; then
    log "clone LicheeRV-Nano-Build（浅克隆）"
    git clone --depth=1 https://github.com/sipeed/LicheeRV-Nano-Build "$NRB_DIR"
  fi
  if [ ! -d "$NRB_DIR/host-tools" ]; then
    log "clone host-tools（交叉工具链，~1 GB）"
    git clone --depth=1 https://github.com/sophgo/host-tools "$NRB_DIR/host-tools"
  fi
  log "构建 Docker 编译环境（官方 host/ubuntu）"
  docker build -t "$IMG_BUILDER" "$NRB_DIR/host/ubuntu"
  log "准备完成。下一步：$0 base"
}

cmd_base() {
  [ -d "$NRB_DIR" ] || die "先跑 $0 prepare"
  log "开始编基础镜像。首次 3–6 h，产物在 $NRB_DIR/install/"
  # 官方脚本要求 bash；build_all 在 qt5 上偶发失败，失败就重跑一次
  docker run --rm -it \
    -v "$NRB_DIR":/work \
    -w /work \
    "$IMG_BUILDER" \
    bash -lc 'set -e; source build/cvisetup.sh; defconfig sg2002_licheervnano_sd; build_all || build_all'

  ls -lh "$NRB_DIR"/install/*/images/*.img* 2>/dev/null || warn "没找到 img，看上面的编译日志"
}

cmd_maixpy() {
  [ -d "$MAIXPY_DIR" ] || {
    log "clone MaixPy（只需要 tools/os 和 examples）"
    git clone --depth=1 https://github.com/sipeed/MaixPy "$MAIXPY_DIR"
  }

  local base_img
  base_img="$(ls -t "$NRB_DIR"/install/*/images/*.img 2>/dev/null | head -1 || true)"
  [ -n "$base_img" ] || die "没找到基础镜像，先跑 $0 base"

  if [ -z "${MAIXPY_WHL:-}" ]; then
    warn "没有设置 MAIXPY_WHL。去下面地址下载同一版本的 whl："
    warn "  https://github.com/sipeed/MaixPy/releases"
    warn "然后：MAIXPY_WHL=/path/MaixPy-x.y.z-py3-none-any.whl $0 maixpy"
    return 1
  fi
  if [ -z "${BUILTIN_DIR:-}" ]; then
    warn "没有设置 BUILTIN_DIR。同一个 release 里下 builtin_files.tar.xz 并解压："
    warn "  tar xf builtin_files.tar.xz -C $WORKDIR/builtin_files"
    warn "然后：BUILTIN_DIR=$WORKDIR/builtin_files $0 maixpy"
    return 1
  fi

  log "打包 MaixCAM 镜像（base=$base_img, device=$DEVICE, skip_apps=$SKIP_APPS）"
  ( cd "$MAIXPY_DIR/tools/os" && \
    ./gen_os.sh "$base_img" "$MAIXPY_WHL" "$BUILTIN_DIR" "$SKIP_APPS" "$DEVICE" )

  ls -lh "$MAIXPY_DIR"/tools/os/tmp/*.img.xz 2>/dev/null || warn "没找到产物"
  log "烧录：MaixVision「烧录」选上面的 .img.xz，或用 Sipeed USB 烧录工具"
}

case "${1:-}" in
  prepare) check_env; cmd_prepare ;;
  base)    check_env; cmd_base ;;
  maixpy)  cmd_maixpy ;;
  all)     check_env; cmd_prepare; cmd_base; cmd_maixpy ;;
  *)       sed -n '2,30p' "$0" ;;
esac
