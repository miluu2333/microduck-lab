"""Visual observations and bounded skills for the PC simulation. RGB only."""
from dataclasses import dataclass
import math
import re

import numpy as np

COLOURS = {"red": "红", "green": "绿", "blue": "蓝"}
ACTION_WORDS = {
    "left": {"左", "左转", "向左", "向左转", "原地左转", "left", "turn left"},
    "right": {"右", "右转", "向右", "向右转", "原地右转", "right", "turn right"},
    "go": {"前进", "向前", "直行", "向前走", "前进一点", "forward", "go forward"},
}


def parse(prompt):
    text = prompt.strip().lower().strip("。.！! ")
    if re.match(r"^(停|刹车|急停|停止|待机|暂停|取消|stop\b|halt\b|brake\b)", text):
        return "stop", None
    for action, words in ACTION_WORDS.items():
        if text in words:
            return action, None
    text = text.removeprefix("联动").strip(" ，")
    english = re.fullmatch(r"(?:(?:find|seek|approach|align|face|track) (?:the )?)?"
                           r"(red|green|blue)(?: (?:circle|sign|marker|target))?", text)
    if english:
        return "target", english[1]
    chinese = re.fullmatch(r"(?:寻找|找到|找|靠近|前往|追踪|对准|面向|转向|看向|跟踪|看见)?"
                           r"([红绿蓝])色?(?:标志|目标|圆点|标记|球|色块)"
                           r"(?:并靠近后停稳|并靠近|后停稳|后停止|并停稳|然后停下|并停下|并停车|转向停稳)?",
                           re.sub(r"[\s。！!，,\.→]+", "", text))
    if chinese:
        return "target", next(name for name, zh in COLOURS.items() if zh == chinese[1])
    return "unknown", None


@dataclass(frozen=True)
class Candidate:
    box: tuple
    signature: tuple
    offset: float
    width: float
    color: str

    def crop(self, rgb):
        x, y, w, h = self.box
        pad = max(w, h) // 3
        return rgb[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]


def candidates(rgb):
    import cv2
    h, w = rgb.shape[:2]
    # Saturation proposes regions, independently of which colour the user requests.
    mask = (np.ptp(rgb, axis=2) > 70).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    for idx in sorted(range(1, n), key=lambda i: int(stats[i, 4]), reverse=True)[:5]:
        x, y, bw, bh, area = map(int, stats[idx])
        if area < max(18, w*h*.0003) or area < bw*bh*.36:
            continue
        region = rgb[y:y+bh, x:x+bw]
        avg = region[labels[y:y+bh, x:x+bw] == idx].mean(axis=0)
        if max(avg) < 90:
            continue
        color = tuple(COLOURS)[int(avg.argmax())]
        if max(avg) - sorted(avg)[1] < 40:
            color = "unknown"
        # Mean chromaticity, no positions, poses, movements or unmasked background.
        signature = tuple((avg / avg.sum()).tolist())
        yield Candidate((x, y, bw, bh), signature,
                        float((w-1-2*centroids[idx, 0])/w), bw/w, color)


def action(reason, vx=0., wz=0., **extra):
    return dict(vx=vx, vy=0., wz=wz, ttl_ms=1000, reason=reason, **extra)


def skill(command, target, candidate, form, state):
    if command == "go":
        return action("直行", vx=.22 if form == "walk" else .19, skill="go")
    if command in ("left", "right"):
        left = command == "left"
        return action("向左转" if left else "向右转", wz=.40 if left else -.40, skill=command)
    if command != "target":
        return action("未识别指令，保持停止", skill="hold")
    label = COLOURS[target] + "色标志"
    if candidate is None:
        return action("搜索" + label, wz=.34, skill="search")
    if candidate.width >= .25:
        return action("已靠近" + label + "，停车", skill="hold")
    angle = math.atan(.8693 * candidate.offset) + float(state.get("pan", 0.))
    if abs(angle) > .085:
        return action("对准" + label, wz=max(-.56, min(.56, angle * 1.7)), skill="align")
    return action("靠近" + label, vx=.22 if form == "walk" else .21,
                  wz=angle * 1.25, skill="approach")

