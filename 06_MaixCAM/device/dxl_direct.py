#!/usr/bin/env python3
"""MaixCAM Pro 直驱 DYNAMIXEL 总线（不经 MCU 桥）。

这是"砍掉 ESP"方案的验证工具 + 生产驱动。用法：

    # 1) 先测总线：能不能 1 Mbaud、误码多少、每 tick 多久
    python dxl_direct.py --baud 1000000 --bench

    # 2) 只 ping，确认 14 颗都在
    python dxl_direct.py --baud 1000000 --ping

    # 3) 误码率（读 500 次位置，统计 CRC 失败/超时）
    python dxl_direct.py --baud 1000000 --ber 500

结论怎么读：
  * bench 的 per-tick < 8 ms  → 50 Hz 有余量（20 ms 预算）
  * per-tick 8–14 ms          → 能把反馈降到 25 Hz 用
  * per-tick > 18 ms          → 这个波特率不可行，换 1 Mbaud 或上 MCU
  * ber 的失败率 > 0.5%       → 该波特率不可用（UM 说 115200 验证过，其它自测）

⚠️ 物理层：MaixCAM 的 UART 是 TX/RX 四线，XL330 是单线半双工。
   本脚本假设你做了**自动方向电路**（74HC123 单稳 + 74HC126，见
   ../hardware/接线.md §3.1），软件不需要切 DIR。
   如果你用手动 DIR 引脚，Python 在 1 Mbaud 下切不过来（1 字节 = 10 µs），
   必须用 C/Rust 或小核 RTOS。

⚠️ 本文件在 PC 上不能直接跑（依赖 maix.uart），但协议打包部分可以离线自测：
   python dxl_direct.py --selftest
"""

from __future__ import annotations

import struct
import sys

# ---------------- 配置 ----------------
N_JOINTS = 14
JOINT_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15]
HOMING = [0, 0, 0, -512, 0, 0, 0, 0, 0, 0, 0, 0, -512, 0]

ADDR_TORQUE_ENABLE = 64
ADDR_OPERATING_MODE = 11
ADDR_P_GAIN = 84
ADDR_GOAL_POSITION = 116
ADDR_PRESENT_VELOCITY = 128
ADDR_PRESENT_POSITION = 132

POSITION_MODE = 3
KP_FIRMWARE = 200
COUNTS_PER_REV = 4096.0
DEG_PER_COUNT = 0.229          # 速度单位 rev/min 的换算系数


# ---------------- Protocol 2.0 ----------------
def _make_crc_table():
    """DYNAMIXEL Protocol 2.0 的 CRC-16：poly 0x8005，MSB-first，init 0。
    注意：不是常见的反射式 CRC-16/ARC（那会让整条总线直接不认包）。
    已用官方 dynamixel_sdk 的 updateCRC 做过 300 组随机数据比对。"""
    table = []
    for i in range(256):
        c = i << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x8005) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
        table.append(c)
    return table


_CRC_TABLE = _make_crc_table()


def crc16(data: bytes) -> int:
    c = 0
    for b in data:
        c = ((c << 8) ^ _CRC_TABLE[((c >> 8) ^ b) & 0xFF]) & 0xFFFF
    return c


def build_packet(dev_id: int, inst: int, param: bytes = b"") -> bytes:
    body = bytes([dev_id]) + struct.pack("<H", len(param) + 3) + bytes([inst]) + param
    pkt = b"\xff\xff\xfd\x00" + body
    # CRC 覆盖「4 字节包头 + 包体」，不是只覆盖包体。
    # 官方 SDK 的原话是 updateCRC(0, txpacket, total_len - 2)，txpacket 从 0xFF 开始。
    return pkt + struct.pack("<H", crc16(pkt))


def build_sync_write(goal_counts) -> bytes:
    p = struct.pack("<HH", ADDR_GOAL_POSITION, 4)
    for i, c in enumerate(goal_counts):
        p += bytes([JOINT_IDS[i]]) + struct.pack("<i", int(c))
    return build_packet(0xFE, 0x83, p)


def build_sync_read() -> bytes:
    p = struct.pack("<HH", ADDR_PRESENT_POSITION, 8)
    p += bytes(JOINT_IDS)
    return build_packet(0xFE, 0x82, p)


def parse_status_packets(buf: bytes):
    """从字节流里抠出所有 status packet，返回 [(id, err, data), ...]。"""
    out = []
    i = 0
    n = len(buf)
    while i + 10 <= n:
        if buf[i:i + 4] != b"\xff\xff\xfd\x00":
            i += 1
            continue
        dev_id = buf[i + 4]
        ln = buf[i + 5] | (buf[i + 6] << 8)
        if ln < 3 or i + 4 + 1 + 2 + ln > n:
            i += 1
            continue
        hdr_body = buf[i:i + 4 + 1 + 2 + ln - 2]      # 包头 + ID + LEN + ERR + DATA
        crc = buf[i + 4 + 1 + 2 + ln - 2] | (buf[i + 4 + 1 + 2 + ln - 1] << 8)
        if crc16(hdr_body) != crc:
            i += 1
            continue
        err = buf[i + 7]
        data = buf[i + 8:i + 8 + ln - 3]
        out.append((dev_id, err, data))
        i += 4 + 1 + 2 + ln
    return out


def rad2count(rad: float, idx: int) -> int:
    return int(round(2048 + rad * COUNTS_PER_REV / 6.283185307179586 + HOMING[idx]))


def count2rad(cnt: int, idx: int) -> float:
    return (cnt - 2048 - HOMING[idx]) * 6.283185307179586 / COUNTS_PER_REV


# ---------------- 直驱总线 ----------------
class DxlBus:
    """和 vla_client.Bridge 同样的接口，便于互换。"""

    def __init__(self, device="/dev/ttyS1", baud=1000000, read_div=2, verbose=True):
        from maix import uart  # 只在板子上 import

        self.ser = uart.UART(device, baud)
        self.ser.read()                    # 清掉上电残留
        self.read_div = read_div           # 每 N 次 set 读一次反馈
        self._tick = 0
        self._rx = b""
        self.last_state = ([0.0] * N_JOINTS, [0.0] * N_JOINTS, 0)
        self.state_ts = 0
        self.verbose = verbose
        self.torque_on = False
        self.bench_ms = []

    # ---- 底层 ----
    def _drain(self):
        self.ser.read()

    def _read_until(self, timeout_ms: int):
        """尽量多读一点，直到超时。"""
        buf = b""
        deadline = timeout_ms
        while deadline > 0:
            chunk = self.ser.read(512, 1)
            if chunk:
                buf += chunk
            deadline -= 1
            if len(buf) > 512:
                break
        return buf

    # ---- 配置 ----
    def setup(self):
        """逐颗写：位置模式、P=200、I/D=0、松力矩。返回找到的颗数。"""
        found = 0
        for i, sid in enumerate(JOINT_IDS):
            self._drain()
            self.ser.write(build_packet(sid, 0x01))     # ping
            buf = self._read_until(3)
            if not parse_status_packets(buf):
                continue
            found += 1
            for addr, val, width in ((ADDR_TORQUE_ENABLE, 0, 1),
                                     (ADDR_OPERATING_MODE, POSITION_MODE, 1),
                                     (ADDR_P_GAIN, KP_FIRMWARE, 2)):
                self._drain()
                p = struct.pack("<H", addr) + (struct.pack("<B", val) if width == 1
                                               else struct.pack("<H", val))
                self.ser.write(build_packet(sid, 0x03, p))
                self._read_until(2)
        if self.verbose:
            print(f"setup: 找到 {found}/{N_JOINTS} 颗")
        return found

    def torque(self, on: bool):
        for sid in JOINT_IDS:
            self._drain()
            self.ser.write(build_packet(sid, 0x03,
                                        struct.pack("<HB", ADDR_TORQUE_ENABLE, 1 if on else 0)))
            self._read_until(2)
        self.torque_on = on

    # ---- 50 Hz 主路径 ----
    def set_targets(self, q):
        counts = [rad2count(q[i], i) for i in range(N_JOINTS)]
        self._drain()
        self.ser.write(build_sync_write(counts))
        self._tick += 1
        if self.torque_on and self._tick % self.read_div == 0:
            self._read_feedback()

    def _read_feedback(self):
        self._drain()
        self.ser.write(build_sync_read())
        buf = self._read_until(4)
        q = list(self.last_state[0])
        dq = list(self.last_state[1])
        seen = 0
        for sid, err, data in parse_status_packets(buf):
            if len(data) < 8:
                continue
            try:
                idx = JOINT_IDS.index(sid)
            except ValueError:
                continue
            pc = struct.unpack_from("<i", data, 0)[0]
            vc = struct.unpack_from("<i", data, 4)[0]
            q[idx] = count2rad(pc, idx)
            dq[idx] = vc * DEG_PER_COUNT * 6.283185307179586 / 60.0
            seen += 1
        self.last_state = (q, dq, self.last_state[2])
        if seen:
            from maix import time as mtime
            self.state_ts = mtime.ticks_ms()

    def poll(self):
        return self.last_state


# ---------------- 基准测试 ----------------
def bench(bus: DxlBus, n=200):
    from maix import time as mtime

    print("\n--- 总线基准 ---")
    t0 = mtime.ticks_ms()
    for _ in range(n):
        bus.ser.write(build_sync_write([2048] * N_JOINTS))
    w_ms = (mtime.ticks_ms() - t0) / n
    print(f"sync write (广播, 84 B)      : {w_ms:6.2f} ms/次")

    t0 = mtime.ticks_ms()
    ok = 0
    for _ in range(n):
        bus.ser.read()
        bus.ser.write(build_sync_read())
        buf = bus._read_until(4)
        pk = [p for p in parse_status_packets(buf) if len(p[2]) >= 8]
        ok += 1 if len(pk) >= N_JOINTS else 0
    r_ms = (mtime.ticks_ms() - t0) / n
    print(f"sync read  (14 回包, 252 B)  : {r_ms:6.2f} ms/次，完整回包率 {ok / n * 100:.1f}%")

    tick = w_ms + r_ms
    print(f"\n每 tick 合计                 : {tick:6.2f} ms  (50 Hz 预算 20 ms)")
    if tick < 8:
        print("→ 结论：余量充足，可以直接当主控")
    elif tick < 14:
        print("→ 结论：把反馈降到 25 Hz 可用")
    else:
        print("→ 结论：50 Hz 全反馈不可行，换 1 Mbaud 或上 MCU")


def ber_test(bus: DxlBus, n=500):
    print(f"\n--- 误码率（{n} 次读位置）---")
    fail = 0
    for _ in range(n):
        bus.ser.read()
        bus.ser.write(build_packet(JOINT_IDS[0], 0x02, struct.pack("<HH", ADDR_PRESENT_POSITION, 4)))
        buf = bus._read_until(3)
        if not [p for p in parse_status_packets(buf) if p[1] == 0]:
            fail += 1
    rate = fail / n * 100
    print(f"失败 {fail}/{n} = {rate:.2f}%")
    print("→ " + ("可用" if rate < 0.5 else "不可用：这个波特率丢包，换 1 Mbaud 或上 MCU"))


def selftest():
    """PC 上离线验证协议打包（不需要硬件）。"""
    pkt = build_packet(1, 0x01)
    # 基准来自官方 dynamixel_sdk：
    #   Protocol2PacketHandler().updateCRC(0, b"\xff\xff\xfd\x00\x01\x03\x00\x01", 8) == 0x4E19
    assert pkt.hex().upper() == "FFFFFD0001030001" + "194E", pkt.hex()
    assert crc16(bytes.fromhex("FFFFFD0001030001")) == 0x4E19
    sw = build_sync_write([2048] * N_JOINTS)
    assert len(sw) == 84, len(sw)
    sr = build_sync_read()
    assert len(sr) == 28, len(sr)
    # 自造一个 status packet 验证解析（LEN = ERR 1 + DATA 8 + CRC 2 = 11）
    data8 = struct.pack("<i", 2048) + struct.pack("<i", 0)
    body = bytes([7]) + struct.pack("<H", 11) + bytes([0]) + data8
    st = b"\xff\xff\xfd\x00" + body
    st += struct.pack("<H", crc16(st))
    out = parse_status_packets(st + st)
    assert len(out) == 2 and out[0][0] == 7 and len(out[0][2]) == 8, out
    print("selftest OK: ping 包 CRC、sync write 84 B、sync read 28 B、status 解析")


def main():
    args = sys.argv[1:]
    if "--selftest" in args:
        selftest()
        return 0

    def opt(name, default=None, cast=str):
        if name in args:
            return cast(args[args.index(name) + 1])
        return default

    baud = opt("--baud", 1000000, int)
    dev = opt("--dev", "/dev/ttyS1")
    print(f"打开 {dev} @ {baud} baud")
    bus = DxlBus(dev, baud)
    n = bus.setup()

    if "--ping" in args:
        print(f"结果：{n}/{N_JOINTS} 颗在线")
        return 0 if n == N_JOINTS else 1
    if "--ber" in args:
        ber_test(bus, opt("--ber", 500, int))
        return 0
    if "--bench" in args:
        bus.torque(True)
        bench(bus, opt("--cycles", 200, int))
        bus.torque(False)
        return 0

    print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
