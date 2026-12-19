#!/bin/sh
# =============================================================================
# MaixCAM Pro 一次性初始化（在板子上跑，不是电脑上）
#
#   scp 06_MaixCAM/device/bootstrap.sh root@<ip>:/root/
#   ssh root@<ip> 'sh /root/bootstrap.sh'
#
# 做的事：pip 换源、装 websocket-client、建工作目录、打印自检结果。
# 不动系统文件，不重编固件，装坏了重刷 TF 卡也能回来。
# =============================================================================
set -e

APP_DIR=/root/microduck
PIP_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple

echo "== 1/4 基本信息 =="
uname -a
echo "内存: $(free -m | awk '/Mem:/{print $2" MB total, "$4" MB free"}')"
echo "温度: $(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | head -1)"
echo "存储: $(df -h / | awk 'NR==2{print $4" free"}')"

echo "== 2/4 网络 =="
IP=$(ip route get 1.1.1.1 2>/dev/null | awk '{print $7; exit}')
echo "IP: ${IP:-未联网}"
if ping -c 2 -W 2 223.5.5.5 >/dev/null 2>&1; then
  echo "外网: OK"
else
  echo "外网: 不通 —— 检查 /boot/wifi.ssid 和 /boot/wifi.pass（内容不能带换行）"
fi

echo "== 3/4 pip 换源 + 依赖 =="
pip config set global.index-url "$PIP_MIRROR" 2>/dev/null || true
if python -c "import websocket" 2>/dev/null; then
  echo "websocket-client: 已安装"
else
  pip install websocket-client || echo "安装失败：多半是没网，或该包版本需要 C 扩展"
fi

echo "== 4/4 工作目录 =="
mkdir -p "$APP_DIR"
echo "请把 protocol.py 和 vla_client.py 放到 $APP_DIR"
ls -l "$APP_DIR" 2>/dev/null || true

echo
echo "== 自检 =="
python - <<'PY'
import sys
print("python", sys.version.split()[0])
for mod in ("numpy", "cv2", "websocket"):
    try:
        m = __import__(mod)
        print(f"  {mod:10s} OK  {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"  {mod:10s} MISSING ({e})")
try:
    from maix import camera, uart
    print("  maix      OK")
    print("  uart devs", uart.list_devices())
except Exception as e:
    print("  maix      FAIL", e)
PY

echo
echo "完成。下一步：编辑 $APP_DIR/vla_client.py 里的 CLOUD_URL / TOKEN，然后"
echo "  cd $APP_DIR && python vla_client.py"
