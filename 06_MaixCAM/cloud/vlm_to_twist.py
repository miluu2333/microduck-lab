#!/usr/bin/env python3
"""vlm_to_twist.py —— 最小"云端 VLM → 速度指令"链路（演示用）

为什么需要这个文件
------------------
MaixCAM **Pro** 上跑不了板端 VLM（官方三个 VLM 例程都写 Not Supported: MaixCAM，
只有 MaixCAM2 的 AX630C NPU 能跑 SmolVLM-256M / Qwen3-VL-2B-INT4）。
所以在 Pro 上，VLM 只能放在电脑或云端，板子负责拍图 + 发图 + 执行。

这个脚本演示最关键的**契约层**：一张图 + 一句话 → 一个 JSON → (vx, vy, yaw)。
它证明"VLM 出慢指令、策略出 50 Hz 动作"这条分层是真的能接上的。

用法
----
    export VLM_BASE_URL=https://api.openai.com/v1     # 任何 OpenAI 兼容端点
    export VLM_API_KEY=sk-...
    export VLM_MODEL=gpt-4o-mini                      # 或 qwen-vl-max / glm-4v ...

    python vlm_to_twist.py --image frame.jpg
    python vlm_to_twist.py --image frame.jpg --goal "走到桌前"

输出：
    {"vx": 0.12, "vy": 0.0, "yaw": -0.3, "reason": "桌在右前方，空间够"}

注意
----
1. 速度必须夹在你机器人的能力范围内：前进 0–0.25 m/s（velstand 有死区，<0.22 不走），
   后退/横移这个策略不支持，所以 vy 只能给 0。
2. VLM 一次调用 300 ms–2 s，只能 2–5 Hz，**绝不能进 50 Hz 控制环**。
3. 解析失败时返回全零（停），不要"猜一个"——错误的速度比不走更危险。
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys

# 机器人真实能力（来自 04_预训练策略/manifest.json 与实测）
LIMITS = {"vx": (0.0, 0.25), "vy": (0.0, 0.0), "yaw": (-0.6, 0.6)}

SYSTEM_PROMPT = """你是一台 25 cm 双足机器鸭的决策模块。
你只能输出一个 JSON 对象，不要任何解释文字、不要 markdown。

可用动作（单位：m/s、rad/s）：
  vx: 前进速度，0 到 0.25；0 表示停住
  vy: 固定为 0（这台机器不能横移）
  yaw: 转向角速度，-0.6 到 0.6，正为左转

决策原则：
1. 前方 40 cm 内有障碍就 vx=0，只允许原地转向。
2. 目标在画面右侧就给负 yaw，左侧给正 yaw。
3. 不确定时输出 vx=0，宁可不动。
4. reason 用不超过 20 个汉字说明依据。

只输出：{"vx": <float>, "vy": 0.0, "yaw": <float>, "reason": "<文字>"}"""


def encode_image(path: str) -> tuple[str, str]:
    with open(path, "rb") as f:
        raw = f.read()
    ext = os.path.splitext(path)[1].lower().lstrip(".") or "jpeg"
    if ext == "jpg":
        ext = "jpeg"
    return base64.b64encode(raw).decode(), f"image/{ext}"


def call_vlm(image_path: str, goal: str) -> dict:
    try:
        import requests
    except ImportError:
        sys.exit("需要 requests：pip install requests")

    base = os.environ.get("VLM_BASE_URL", "").rstrip("/")
    key = os.environ.get("VLM_API_KEY", "")
    model = os.environ.get("VLM_MODEL", "")
    if not (base and key and model):
        sys.exit("请设置 VLM_BASE_URL / VLM_API_KEY / VLM_MODEL")

    b64, mime = encode_image(image_path)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"任务：{goal}\n看清画面后给出下一步速度。"},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            },
        ],
        "temperature": 0.1,
        "max_tokens": 120,
    }
    r = requests.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json=payload,
        timeout=20,
    )
    r.raise_for_status()
    return json.loads(r.json()["choices"][0]["message"]["content"])


def clamp(cmd: dict) -> dict:
    out = {"vx": 0.0, "vy": 0.0, "yaw": 0.0, "reason": str(cmd.get("reason", ""))[:40]}
    for k, (lo, hi) in LIMITS.items():
        try:
            v = float(cmd.get(k, 0.0))
        except (TypeError, ValueError):
            v = 0.0
        out[k] = max(lo, min(hi, v))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="一张 320×240 的 JPEG")
    ap.add_argument("--goal", default="在房间里向前走，遇到障碍就避开")
    ap.add_argument("--dry-run", action="store_true", help="不联网，只打印将要发送的内容")
    args = ap.parse_args()

    if args.dry_run:
        print(json.dumps({"system": SYSTEM_PROMPT, "goal": args.goal}, ensure_ascii=False, indent=2))
        return 0

    try:
        raw = call_vlm(args.image, args.goal)
    except Exception as e:  # 网络/额度/格式错误统一按"停"处理
        print(json.dumps({"vx": 0.0, "vy": 0.0, "yaw": 0.0, "reason": f"VLM 失败: {type(e).__name__}"},
                         ensure_ascii=False))
        return 1

    print(json.dumps(clamp(raw), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
