"""Versioned per-task reward multipliers shared by the viewer and residual trainer.

Profiles never contain labels, demonstrations, file paths, commands, or evaluation thresholds.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

SCHEMA = "microduck.r23c.reward.v2"
LEGACY = "microduck.r23c.reward.v1"
ADDED = {"rise": "head_margin", "balance": "head_follow"}
LIMIT = 3.0
KEYS = {
    "rise": (
        "progress",
        "support",
        "upright",
        "capture",
        "speed",
        "yaw",
        "first",
        "steady",
        "relapse",
        "head_margin",
        "slip",
        "clip",
        "overrun",
    ),
    "balance": (
        "support",
        "upright",
        "capture",
        "speed",
        "yaw",
        "drift",
        "recover",
        "head_follow",
        "steady",
        "invalid",
        "slip",
        "clip",
        "overrun",
    ),
    "gait": (
        "forward",
        "speed",
        "yaw",
        "direction",
        "switch",
        "brake",
        "upright",
        "capture",
        "invalid",
        "slip",
        "clip",
        "overrun",
    ),
}
# Titles and units for the desktop lab. Coefficients live in objectives.py.
NOTES = {
    "head_margin": (
        "头颈近限位",
        "默认关闭。实测头颈任一轴进入行程两端各 3% 时逐渐扣分，到达边界后每秒最多扣 1 分。没有修改模型限位。",
    ),
    "head_follow": (
        "回稳后跟随",
        "默认关闭。回稳后分别比较四轴实测角与原始指令。按颈俯仰、头俯仰、偏航、侧摆分别用 0.14、0.18、0.15、0.08 弧度归一化再取平均，零误差每秒加 0.4 分。失稳时不计。",
    ),
    "progress": (
        "翻身与抬高",
        "倾斜角余弦归一化，加上躯干高度相对 11 cm 的进度。躺着也可能获得部分分数。",
    ),
    "support": (
        "脚底承重",
        "躯干高于 8 cm、倾角小于 22°、非脚触地力小于 1 N 且至少一脚超过 0.25 N 时给分。",
    ),
    "upright": ("躯干直立", "倾角越接近零越好，按 11° 尺度指数衰减。"),
    "capture": ("动态重心", "用重心和速度估算捕获点，越接近脚底受力中心给分越高，尺度 4.5 cm。"),
    "forward": (
        "直行推进",
        "新增项，默认关闭。只在直行且姿态有效、有脚承重时，按实测前进速度与目标之比计分，每秒限制在 −1 到 1 分。仍需检查滑动和迈步。",
    ),
    "speed": (
        "平移跟踪",
        "按前进速度误差与横向速度计分，尺度为 0.13 和 0.11 m/s。静止指令下奖励低速度。",
    ),
    "yaw": ("转速跟踪", "按实际偏航速度与目标的差值计分，误差尺度 0.5 rad/s。"),
    "first": ("首次站稳", "连续稳定 1 秒首次达成时加 0.22 分。每回合只发一次。"),
    "steady": (
        "持续站稳",
        "稳定要求倾角不超过 10°、高度至少 8 cm、速度不超过 0.11 m/s、角速不超过 1.4 rad/s、脚承重且身体未触地。",
    ),
    "relapse": ("站稳后复跌", "首次站稳后，倾角达到 30°、身体触地或高度低于 6.6 cm 均按时间扣分。"),
    "drift": ("原地漂移", "按离场景原点的水平距离对数扣分。验收另用推前位置做基准。"),
    "recover": ("推后回正", "推力结束后连续稳定 0.4 秒才奖励，恢复越慢加分越少，1.25 秒后不再加分。"),
    "invalid": ("失稳姿态", "躯干高度不超过 8 cm、倾角达到 22° 或非脚触地力达到 1 N 时按时间扣分。"),
    "direction": ("航向保持", "比较当前航向和从指令积分的航向，避免直行跑偏和转弯过头。"),
    "switch": ("有效换脚", "直行中单脚承重至少 60 ms、交替间隔至少 140 ms，前进且姿态良好才奖励。"),
    "brake": ("停车站稳", "目标归零且达到稳定条件后按时间给分。"),
    "slip": ("支撑脚滑动", "按承重脚水平速度的较大值扣分，0.5 m/s 截止。它是滑动的近似指标。"),
    "clip": (
        "目标角裁剪",
        "按最严重的目标角截断量扣分。含原策略越界，调大此项无法直接修复原策略的固定输出。",
    ),
    "overrun": ("关节实测越限", "按仿真关节实际越限的最大角度扣分。调权不会改变关节硬限位。"),
}


def defaults():
    return {
        "schema": SCHEMA,
        "weights": {
            task: {k: (0.0 if k in ("forward", "head_margin", "head_follow") else 1.0) for k in keys}
            for task, keys in KEYS.items()
        },
    }


def validate(obj):
    if (
        not isinstance(obj, dict)
        or set(obj) != {"schema", "weights"}
        or obj["schema"] not in (SCHEMA, LEGACY)
    ):
        raise ValueError("incompatible R23C reward profile")
    w = obj["weights"]
    if not isinstance(w, dict) or set(w) != set(KEYS):
        raise ValueError("exactly three tasks required")
    result = defaults()
    for task, keys in KEYS.items():
        data = w[task]
        if obj["schema"] == LEGACY and task in ADDED:
            if not isinstance(data, dict) or set(data) != set(keys) - {ADDED[task]}:
                raise ValueError("invalid legacy terms")
            data = {**data, ADDED[task]: 0.0}
        if not isinstance(data, dict) or set(data) != set(keys):
            raise ValueError(f"incorrect reward terms for {task}")
        for k in keys:
            x = data[k]
            if type(x) not in (int, float) or not (0 <= x <= LIMIT) or not math.isfinite(x):
                raise ValueError(f"{task}.{k} must be a finite multiplier in [0, {LIMIT}]")
            result["weights"][task][k] = float(x)
        if not any(data.values()):
            raise ValueError(f"{task} has no active terms")
    return result


def read_profile(path):
    if path.stat().st_size > 32768:
        raise ValueError("profile exceeds 32 KiB")
    return validate(json.loads(path.read_text(encoding="utf-8-sig")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check a lab export without running MuJoCo or training."
    )
    parser.add_argument("profile", type=Path)
    data = read_profile(parser.parse_args().profile)
    print(
        "PASS",
        SCHEMA,
        {
            task: {k: x for k, x in values.items() if x != defaults()["weights"][task][k]}
            for task, values in data["weights"].items()
        },
    )
