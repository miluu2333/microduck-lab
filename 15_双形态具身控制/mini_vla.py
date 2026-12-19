"""A tiny, closed-vocabulary, language-conditioned imitation policy.

No API calls or pretrained foundation model. A language token selects an object
slot from three colour proposals. A shared learned MLP maps the selected visual
features, approach/align token and form to bounded body actions. The parser,
missing-target handling and final cutoffs are deterministic.
"""
from functools import lru_cache
from pathlib import Path
import math
import re

import duck_env
import cv2
import numpy as np

MODEL = duck_env.HERE / "brain" / "mini_vla.npz"
COLOURS = "红绿蓝"
RE = re.compile(r"(寻找|找|靠近|前往|追踪|对准|面向|转向|看向|跟踪)([红绿蓝])色?(标志|目标|圆点|标记|球|色块)(并靠近后停稳|并靠近|后停稳|后停止|并停稳|然后停下|并停车)?")


def intent(text):
    key = re.sub(r"[\s。！!，,\.]+", "", text)
    if key in ("停", "停止", "停车", "急停", "停下", "取消"):
        return -1, False
    hit = RE.fullmatch(key)
    if not hit:
        raise ValueError("小策略支持「对准红色标志」或「寻找红色标志并靠近后停稳」，也可选绿、蓝")
    approach = hit[1] in ("寻找", "找", "靠近", "前往", "追踪", "跟踪") or "靠近" in (hit[4] or "")
    return COLOURS.index(hit[2]), approach


def observe(rgb, colour):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("RGB888 image required")
    h, w = rgb.shape[:2]
    if not (h >= 20 and w >= 20):
        raise ValueError("frame too small")
    large = rgb[:, :, colour].astype(np.int16)
    other = np.maximum(rgb[:, :, (colour + 1) % 3], rgb[:, :, (colour + 2) % 3])
    mask = ((large > 95) & (large - other > 50)).astype(np.uint8)
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    idx = 1 + int(np.argmax(stats[1:, 4]))
    x, y, bw, bh, area = stats[idx]
    if area < max(9, w * h * .00045) or area < .32 * bw * bh:
        return None
    return ((float(centres[idx][0]) * 2 + 1) / w - 1, bw / w, (float(centres[idx][1]) * 2 + 1) / h - 1)


def encode(obs, approach, roll):
    err, width, _ = obs
    return np.array([err, abs(err), (width - .16) * 5., int(approach), int(roll)], dtype=np.float32)


@lru_cache(maxsize=1)
def weights():
    with np.load(MODEL, allow_pickle=False) as f:
        return tuple(f[k].copy() for k in ("W1", "b1", "W2", "b2"))


def network(features, params):
    w1, b1, w2, b2 = params
    return np.clip(np.tanh(features @ w1 + b1) @ w2 + b2, -1., 1.)


def predict(prompt, rgb, form, state):
    if form not in ("walk", "roll"):
        raise ValueError("unsupported form")
    idx, approach = intent(prompt)
    def out(reason, vx=0., wz=0.):
        return dict(vx=float(vx), vy=0., wz=float(wz), reason=reason, ttl_ms=350, backend="mini_vla")
    if idx == -1:
        return out("收到停止")
    obs = observe(rgb, idx)
    if obs is None:
        return out("未见" + COLOURS[idx] + "色标志，向左搜索", wz=.32)
    err, scale, _ = obs
    obs_code = encode(obs, approach, form == "roll")
    raw_v, raw_w = network(obs_code, weights())
    if not math.isfinite(raw_v + raw_w):
        raise ValueError("nonfinite neural action")
    speed = min(.20, max(0., float(raw_v) * .20))
    turn = float(raw_w) * .55
    if abs(err) > .32 or not approach or scale >= .265:
        speed = 0.
    if abs(err) < .04:
        turn = 0.
    if abs(turn) < .015 and speed < .015:
        return out("标志已对准并停稳")
    return out("视觉模仿策略 · " + ("靠近" if speed > 0 else "对准") + COLOURS[idx] + "色标志", speed, turn)

