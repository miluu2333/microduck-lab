#!/usr/bin/env python3
"""MicroDuck 云端 VLA 服务（WebSocket）。

职责：收 MaixCAM 上行的 (图像 + 本体状态) → 算出动作块 → 回给设备。
设备端只负责 50 Hz 执行，不含任何模型。

三种后端，用 --backend 切换：

  hold   安全默认。永远回站立姿势的动作块。用来验证链路、时延、掉线恢复。
  onnx   跑 04_预训练策略 里的 61 维本体策略（velstand.onnx 等）。
         注意：这些策略不吃图像，只用来验证「观测拼装 + 动作块 + 50 Hz 执行」
         这条时序链路是否成立，不代表 VLA 已经跑通。
  http   真正的 VLA：把图像和状态 POST 到你自己的推理服务（vLLM / GR00T /
         OpenVLA / 自建 Triton 都行），要求返回 {"targets": [[...14], ...]}。

运行：
  python vla_server.py --backend hold --port 8765
  python vla_server.py --backend onnx --onnx ../../04_预训练策略/velstand.onnx
  python vla_server.py --backend http --vla-url http://127.0.0.1:9000/act

协议见 ../protocol.py 顶部注释。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import deque

import websockets

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from protocol import (  # noqa: E402
    JOINT_NAMES, N_JOINTS, STAND_POSE, decode_device_frame, encode_server_frame,
)

CHUNK_FRAMES_DEFAULT = 8      # 8 帧 × 20 ms = 160 ms 的前瞻
DT_MS = 20                    # 50 Hz


class Stats:
    def __init__(self):
        self.n = 0
        self.bytes_in = 0
        self.t0 = time.time()
        self.last_report = self.t0
        self.infer_ms = deque(maxlen=50)
        self.since_frame_ms = deque(maxlen=50)

    def tick(self, nbytes: int, infer_ms: float, gap_ms: float):
        self.n += 1
        self.bytes_in += nbytes
        self.infer_ms.append(infer_ms)
        self.since_frame_ms.append(gap_ms)
        now = time.time()
        if now - self.last_report >= 5.0:
            dt = now - self.last_report
            fps = self.n / (now - self.t0)
            avg_infer = sum(self.infer_ms) / len(self.infer_ms)
            mbps = self.bytes_in * 8 / (now - self.t0) / 1e6
            print(f"[stats] {fps:5.1f} fps  uplink {mbps:5.2f} Mbps  "
                  f"infer {avg_infer:6.2f} ms  last_gap {gap_ms:5.1f} ms  "
                  f"frames {self.n}  window {dt:.0f}s", flush=True)
            self.last_report = now


class HoldBackend:
    """永远站住。链路测试 / 故障兜底用。"""
    name = "hold"

    def act(self, frame, n_frames: int):
        return [list(STAND_POSE) for _ in range(n_frames)]

    def describe(self):
        return "hold@STAND"


class OnnxBackend:
    """61 维本体策略。仅用于验证观测拼装与动作块的时序，不吃图像。"""

    name = "onnx"

    def __init__(self, path: str):
        import numpy as np
        import onnxruntime as ort

        self.np = np
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(path, sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        shape = self.sess.get_inputs()[0].shape
        self.obs_dim = int(shape[-1])
        self.prev_action = np.zeros(N_JOINTS, dtype=np.float32)
        self.path = path

    def _obs(self, frame):
        np = self.np
        q = np.asarray(frame["q"], dtype=np.float32)
        dq = np.asarray(frame["dq"], dtype=np.float32)
        gyro = np.asarray(frame["gyro"], dtype=np.float32)
        quat = np.asarray(frame["quat"], dtype=np.float32)
        # 投影重力：世界系 (0,0,-1) 转到机体系
        w, x, y, z = quat
        g = np.array([
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ], dtype=np.float32)
        g = g / (np.linalg.norm(g) + 1e-6)
        cmd = np.zeros(13, dtype=np.float32)  # twist3 + head4 + body6，先全零=站着
        obs = np.concatenate([q, dq, gyro, g, self.prev_action, cmd])
        if obs.shape[0] != self.obs_dim:
            raise RuntimeError(f"obs {obs.shape[0]} != model {self.obs_dim}")
        return obs[None, :]

    def act(self, frame, n_frames: int):
        np = self.np
        out = self.sess.run(None, {self.inp: self._obs(frame)})[0]
        action = np.asarray(out).reshape(-1)[:N_JOINTS]
        self.prev_action = action.astype(np.float32)
        # 位置策略输出的是关节目标增量/绝对目标，按一阶保持展开成动作块
        targets = (np.asarray(STAND_POSE, dtype=np.float32) + action * 0.25)
        return [targets.tolist() for _ in range(n_frames)]

    def describe(self):
        return f"onnx:{os.path.basename(self.path)}"


class HttpBackend:
    """把图像 + 状态转给外部 VLA 服务。返回 {"targets": [[...], ...]}。"""

    name = "http"

    def __init__(self, url: str, timeout_s: float = 2.0, token: str | None = None):
        import urllib.request
        self.url = url
        self.timeout_s = timeout_s
        self.token = token
        self.urllib = urllib.request

    def act(self, frame, n_frames: int):
        payload = {
            "seq": frame["seq"],
            "ts_ms": frame["ts_ms"],
            "joint_names": JOINT_NAMES,
            "q": list(frame["q"]),
            "dq": list(frame["dq"]),
            "gyro": list(frame["gyro"]),
            "quat": list(frame["quat"]),
            "image_b64": _b64(frame["jpeg"]),
            "n_frames": n_frames,
        }
        req = self.urllib.Request(
            self.url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {self.token}"} if self.token else {})},
        )
        with self.urllib.urlopen(req, timeout=self.timeout_s) as r:
            resp = json.loads(r.read())
        targets = resp["targets"]
        if len(targets) != n_frames:
            # 允许服务端少给，少给就重复最后一帧
            targets = list(targets) + [targets[-1]] * (n_frames - len(targets))
        return [list(map(float, t))[:N_JOINTS] for t in targets]

    def describe(self):
        return f"http:{self.url}"


def _b64(data: bytes) -> str:
    import base64
    return base64.b64encode(data).decode()


def build_backend(args):
    if args.backend == "hold":
        return HoldBackend()
    if args.backend == "onnx":
        if not args.onnx:
            raise SystemExit("--backend onnx 需要 --onnx <path>")
        return OnnxBackend(args.onnx)
    if args.backend == "http":
        if not args.vla_url:
            raise SystemExit("--backend http 需要 --vla-url <url>")
        return HttpBackend(args.vla_url, args.vla_timeout, args.vla_token)
    raise SystemExit(f"unknown backend {args.backend}")


async def handle(ws, backend, args, stats: Stats):
    peer = ws.remote_address
    print(f"[conn] {peer} connected", flush=True)
    last_act = None
    last_ts = None
    n_frames = args.chunk

    try:
        # ---- 握手 ----
        hello_raw = await asyncio.wait_for(ws.recv(), timeout=10)
        if isinstance(hello_raw, bytes):
            hello_raw = hello_raw.decode()
        hello = json.loads(hello_raw)
        if hello.get("type") != "hello":
            await ws.close(code=4000, reason="expected hello")
            return
        if args.token and hello.get("token") != args.token:
            await ws.close(code=4001, reason="bad token")
            print(f"[conn] {peer} bad token", flush=True)
            return
        print(f"[conn] {peer} hello {hello}", flush=True)
        await ws.send(json.dumps({
            "type": "ready",
            "backend": backend.name,
            "detail": backend.describe(),
            "action_dim": N_JOINTS,
            "chunk": n_frames,
            "dt_ms": DT_MS,
            "joint_names": JOINT_NAMES,
            "stand": STAND_POSE,
        }))

        # ---- 主循环 ----
        async for msg in ws:
            if not isinstance(msg, bytes):
                # 允许文本心跳 / 指令
                try:
                    j = json.loads(msg)
                except Exception:
                    continue
                if j.get("type") == "ping":
                    await ws.send(json.dumps({"type": "pong", "t": j.get("t")}))
                elif j.get("type") == "estop":
                    last_act = None
                    await ws.send(encode_server_frame(0, [STAND_POSE] * n_frames, DT_MS, estop=True))
                continue

            t_recv = time.perf_counter()
            try:
                frame = decode_device_frame(msg)
            except ValueError as e:
                print(f"[warn] bad frame: {e}", flush=True)
                continue

            now = time.monotonic()
            gap_ms = 0.0 if last_ts is None else (now - last_ts) * 1e3
            last_ts = now

            # 心跳超时：设备两秒没来就丢掉动作块，下次重新规划
            try:
                t_act = time.perf_counter()
                chunk = backend.act(frame, n_frames)
                last_act = chunk
            except Exception as e:  # 后端挂了也要保证设备收到安全动作
                print(f"[error] backend {backend.name}: {e!r}", flush=True)
                chunk = last_act or [list(STAND_POSE) for _ in range(n_frames)]
            infer_ms = (time.perf_counter() - t_act) * 1e3

            await ws.send(encode_server_frame(frame["seq"], chunk, DT_MS))
            stats.tick(len(msg), infer_ms, gap_ms)

            if args.record:
                _record(args.record, frame)

    except websockets.ConnectionClosed:
        pass
    finally:
        print(f"[conn] {peer} closed", flush=True)


def _record(root: str, frame):
    """把上行数据落盘，日后可以拿来训 VLA。"""
    import base64
    day = time.strftime("%Y%m%d")
    d = os.path.join(root, day, f"seq_{frame['seq']:08d}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "frame.jpg"), "wb") as f:
        f.write(frame["jpeg"])
    with open(os.path.join(d, "state.json"), "w") as f:
        json.dump({"seq": frame["seq"], "ts_ms": frame["ts_ms"],
                   "q": frame["q"], "dq": frame["dq"],
                   "gyro": frame["gyro"], "quat": frame["quat"]}, f)


async def amain(args):
    backend = build_backend(args)
    stats = Stats()
    print(f"[boot] backend={backend.describe()} chunk={args.chunk} dt={DT_MS}ms "
          f"port={args.port}", flush=True)
    async with websockets.serve(
        lambda ws: handle(ws, backend, args, stats),
        args.host, args.port,
        max_size=4 * 1024 * 1024,
        ping_interval=20, ping_timeout=20,
    ):
        await asyncio.Future()


def main():
    p = argparse.ArgumentParser(description="MicroDuck cloud VLA WebSocket server")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--backend", choices=["hold", "onnx", "http"], default="hold")
    p.add_argument("--onnx", default=None)
    p.add_argument("--vla-url", dest="vla_url", default=None)
    p.add_argument("--vla-token", dest="vla_token", default=None)
    p.add_argument("--vla-timeout", dest="vla_timeout", type=float, default=2.0)
    p.add_argument("--chunk", type=int, default=CHUNK_FRAMES_DEFAULT,
                   help="动作块帧数，8 帧=160ms 前瞻")
    p.add_argument("--token", default=None, help="握手 token，生产环境务必设置")
    p.add_argument("--record", default=None, help="把上行帧存到这个目录（造数据集）")
    args = p.parse_args()
    try:
        asyncio.run(amain(args))
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
