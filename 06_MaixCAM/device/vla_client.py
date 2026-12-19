#!/usr/bin/env python3
"""MaixCAM Pro 上的 VLA 瘦客户端（MaixPy v4）。

角色：只做三件事 —— 拍图、透传、按 50 Hz 执行云端下发的关节目标。
所有模型推理都在云端，板子不跑任何网络。

数据流
  camera 320x240 ──JPEG──┐
  MCU 回传的 q/dq/gyro  ──┼── WebSocket ──> 云端 VLA ──> 动作块 ──┐
                          │                                        │
                          └──────── 串口 115200 ──> MCU 桥 ──> 15 个 XL330

为什么必须这样分：
  * MaixCAM 的 UART 官方只保证 115200，而 XL330 总线是 1 Mbaud，
    板子直接驱总线不可靠，所以中间必须有 MCU 桥（见 ../servo_bridge/）。
  * MaixCAM 是 RISC-V，pip 装不了带 C 扩展的包，VLA 依赖（torch）根本装不上。

部署：
  1. 把本文件和 ../protocol.py 放到板子 /root/microduck/
  2. pip install websocket-client
  3. 改下面的 CLOUD_URL / TOKEN
  4. 用 MaixVision 跑一次，或在 /maixapp 里打包成应用并设开机自启
"""

import json
import struct
import threading
import time
import traceback
from collections import deque

from maix import app, camera, display, err, image, pinmap, time as mtime, uart

import sys
sys.path.insert(0, "/root/microduck")
from protocol import (  # noqa: E402
    N_JOINTS, STAND_POSE, decode_server_frame, encode_device_frame,
)

# ---------------- 配置 ----------------
CLOUD_URL = "ws://192.0.2.10:8765"   # 改成你的云端地址；公网用 wss://
TOKEN = ""                               # 生产环境务必设置，和 --token YOUR_TOKEN
SEND_HZ = 15                             # 上行图像频率
CTRL_HZ = 50                             # 执行频率，和训练/部署一致
CAM_W, CAM_H = 320, 240
JPEG_Q = 70

UART_DEV = "/dev/ttyS1"                  # UART1：A19(TX) / A18(RX)
UART_BAUD = 115200
TICK_MS = 1000 // CTRL_HZ

# MCU 桥帧格式（与 servo_bridge.ino 一致）
MCU_SOF = b"\xaa\x55"
MCU_CMD_SET = 0x01        # 14 × int16 毫弧度
MCU_CMD_TORQUE = 0x02     # 1 字节：0 松力矩 / 1 上力矩
MCU_CMD_PING = 0x03
MCU_STATE = 0x81          # 14 × int16 位置 + 14 × int16 速度 + 1 字节状态


def crc8(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def mcu_frame(typ: int, payload: bytes = b"") -> bytes:
    body = bytes([len(payload), typ]) + payload
    return MCU_SOF + body + bytes([crc8(body)])


class Bridge:
    """MaixCAM ↔ MCU 舵机桥。"""

    def __init__(self):
        err.check_raise(pinmap.set_pin_function("A19", "UART1_TX"), "UART1_TX pinmap failed")
        err.check_raise(pinmap.set_pin_function("A18", "UART1_RX"), "UART1_RX pinmap failed")
        self.ser = uart.UART(UART_DEV, UART_BAUD)
        self.ser.read()  # 丢掉上电残留
        self._rx = b""
        self.last_state = (list(STAND_POSE), [0.0] * N_JOINTS, 0)
        self.state_ts = 0
        self.ser.write(mcu_frame(MCU_CMD_TORQUE, b"\x01"))
        time.sleep(0.2)

    def set_targets(self, q):
        vals = [max(-32000, min(32000, int(v * 1000))) for v in q]
        self.ser.write(mcu_frame(MCU_CMD_SET, struct.pack("<14h", *vals)))

    def torque(self, on: bool):
        self.ser.write(mcu_frame(MCU_CMD_TORQUE, b"\x01" if on else b"\x00"))

    def poll(self):
        """非阻塞读，返回并缓存最新状态。"""
        data = self.ser.read(256, 0)
        if not data:
            return self.last_state
        self._rx += data
        while True:
            i = self._rx.find(MCU_SOF)
            if i < 0:
                self._rx = self._rx[-1:]
                return self.last_state
            if len(self._rx) < i + 4:
                return self.last_state
            ln = self._rx[i + 2]
            total = i + 3 + ln + 1
            if len(self._rx) < total:
                return self.last_state
            body = self._rx[i + 2:i + 3 + ln]
            crc = self._rx[i + 3 + ln]
            self._rx = self._rx[total:]
            if crc8(body) != crc or ln < 2:
                continue
            typ = body[1]
            if typ == MCU_STATE and ln >= 1 + 28 + 28 + 1:
                pos = struct.unpack_from("<14h", body, 2)
                vel = struct.unpack_from("<14h", body, 2 + 28)
                self.last_state = ([v / 1000.0 for v in pos],
                                   [v / 1000.0 for v in vel], body[58])
                self.state_ts = mtime.ticks_ms()
        return self.last_state


class Cloud:
    """WebSocket 客户端。收发各一个线程，主循环不阻塞。"""

    def __init__(self, bridge: Bridge):
        import websocket
        self.ws_mod = websocket
        self.bridge = bridge
        self.chunk = deque(maxlen=64)     # [(q14), ...]
        self.lock = threading.Lock()
        self.estop = False
        self.connected = False
        self.last_rx_ms = 0
        self.rtt_ms = -1.0
        self.seq = 0
        self.frame = None                 # 最新一帧，只保留一张
        self.ws = None
        self._stop = threading.Event()

    # ---- 连接 ----
    def connect(self):
        import websocket
        self.ws = websocket.create_connection(CLOUD_URL, timeout=5,
                                              enable_multithread=True)
        self.ws.send(json.dumps({"type": "hello", "robot": "microduck",
                                 "obs": 61, "hz": SEND_HZ, "token": TOKEN}))
        ready = json.loads(self.ws.recv())
        if ready.get("type") != "ready":
            raise RuntimeError(f"handshake failed: {ready}")
        self.ws.settimeout(1.0)
        self.connected = True
        self.last_rx_ms = mtime.ticks_ms()
        print("cloud ready:", ready)
        threading.Thread(target=self._reader, daemon=True).start()
        threading.Thread(target=self._sender, daemon=True).start()

    def close(self):
        self._stop.set()
        try:
            self.ws.close()
        except Exception:
            pass

    # ---- 接收动作块 ----
    def _reader(self):
        while not self._stop.is_set():
            try:
                raw = self.ws.recv()
            except Exception as e:
                if self._stop.is_set():
                    return
                # 超时是正常的（1s），其它错误才重连
                if "timed out" in str(e).lower() or "timeout" in str(e).lower():
                    continue
                print("ws recv error:", e)
                self.connected = False
                return
            if isinstance(raw, str):
                continue
            try:
                f = decode_server_frame(raw)
            except ValueError as e:
                print("bad frame:", e)
                continue
            with self.lock:
                if f["estop"]:
                    self.chunk.clear()
                    self.estop = True
                else:
                    self.chunk.extend(f["chunk"])
                self.last_rx_ms = mtime.ticks_ms()

    # ---- 发送图像 + 状态 ----
    def _sender(self):
        next_t = time.perf_counter()
        while not self._stop.is_set():
            if not self.connected or self.frame is None:
                time.sleep(0.01)
                continue
            img, q, dq, gyro, quat = self.frame
            try:
                jpg = img.to_format(image.Format.FMT_JPEG)
                data = jpg.to_bytes()
            except Exception as e:
                print("jpeg encode failed:", e)
                time.sleep(0.05)
                continue
            self.seq = (self.seq + 1) & 0xFFFFFFFF
            try:
                self.ws.send_binary(encode_device_frame(
                    self.seq, mtime.ticks_ms(), q, dq, gyro, quat, data))
            except Exception as e:
                print("ws send error:", e)
                self.connected = False
                return
            next_t += 1.0 / SEND_HZ
            time.sleep(max(0.0, next_t - time.perf_counter()))

    # ---- 主循环取目标 ----
    def next_target(self):
        with self.lock:
            if self.estop:
                return list(STAND_POSE), True
            if self.chunk:
                return self.chunk.popleft(), False
        return None, False

    def age_ms(self):
        return mtime.ticks_ms() - self.last_rx_ms


def main():
    err.check_raise(0, "")  # 触发 maix.err 初始化，保持和其它示例一致
    cam = camera.Camera(CAM_W, CAM_H)
    disp = display.Display()
    bridge = Bridge()
    cloud = Cloud(bridge)

    print("connecting cloud:", CLOUD_URL)
    try:
        cloud.connect()
    except Exception as e:
        print("cloud connect failed:", e)
        print("先用安全模式：原地站立，按 USER 键退出")
        t = mtime.ticks_ms()
        while not app.need_exit():
            bridge.set_targets(STAND_POSE)
            bridge.poll()
            if mtime.ticks_ms() - t > 10000:
                break
            mtime.sleep_ms(20)
        bridge.torque(False)
        return

    last = list(STAND_POSE)
    cur = list(STAND_POSE)
    lost_since = None
    fps_t = mtime.ticks_ms()
    fps_n = 0

    while not app.need_exit():
        t0 = mtime.ticks_ms()

        img = cam.read()
        q, dq, st = bridge.poll()
        cloud.frame = (img, q, dq, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))

        tgt, estop = cloud.next_target()
        if tgt is not None:
            last = tgt
            lost_since = None
        else:
            if lost_since is None:
                lost_since = t0
            age = t0 - lost_since
            if age > 1500:
                # 1.5 s 没有新动作块：原地保持，别继续走
                last = list(STAND_POSE) if estop else last

        # 一阶平滑，避免动作块边界跳变（20 ms 时间常数）
        for i in range(N_JOINTS):
            cur[i] += (last[i] - cur[i]) * 0.35
        bridge.set_targets(cur)

        fps_n += 1
        if t0 - fps_t >= 1000:
            fps = fps_n * 1000.0 / (t0 - fps_t)
            print(f"ctrl {fps:4.1f} Hz  cloud_age {cloud.age_ms():5d} ms  "
                  f"buf {len(cloud.chunk):3d}  state {st}")
            fps_t, fps_n = t0, 0
            disp.show(img)

        dt = mtime.ticks_ms() - t0
        if dt < TICK_MS:
            mtime.sleep_ms(TICK_MS - dt)

    bridge.torque(False)
    cloud.close()
    print("bye")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        time.sleep(2)
