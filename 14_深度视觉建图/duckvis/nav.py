"""导航决策层：规则 / VLM / VLN 三档，统一输出速度意图。

三档的定位（对应 03_文档与链接/前沿技术实验流程.md 的 §04）
------------------------------------------------------------
* **rule**：颜色块/标记检测，毫秒级、可解释、几乎不会错，但只能认"事先见过的东西"；
* **vlm**：一张图 + 一句话 → 一个 JSON，300 ms–2 s，能做"看到什么该往哪走"的判断，
  但要限幅、要超时、要兜底；
* **vln**：目标语义（"走到红色标志"）→ 多步子任务，用 vlm 做子目标判定，
  局部闭环仍由 rule 或跟踪器负责。

三者输出同一份 ``Intent``，所以可以**同一批场景互换对照**，这才是能比的东西。

速度范围来自实机能力：vx ∈ [0, 0.25]（velstand 有死区，<0.22 不走），
vy 恒 0（不支持横移），yaw ∈ [-0.6, 0.6] rad/s。
"""

from __future__ import annotations

import base64
import http.client
import json
import math
import os
import time
import urllib.request
from dataclasses import dataclass, field

import cv2
import numpy as np

# 实机能力边界（04_预训练策略/manifest.json + 07_本地仿真 实测）
LIMITS = {"vx": (0.0, 0.25), "vy": (0.0, 0.0), "yaw": (-0.6, 0.6)}
DEADBAND_VX = 0.22        # 低于这个速度策略不动，宁可 0 也不要抖动
MAX_TTL_S = 1.0           # 与板端 /intent 的 1000 ms 上限一致


@dataclass
class Intent:
    vx: float = 0.0
    vy: float = 0.0
    yaw: float = 0.0
    source: str = "hold"
    reason: str = ""
    confidence: float = 0.0
    ttl_s: float = 1.0
    t_created: float = field(default_factory=time.monotonic)
    latency_ms: float = 0.0

    def clamped(self) -> "Intent":
        vx = float(np.clip(self.vx, *LIMITS["vx"]))
        if 0.0 < vx < DEADBAND_VX:
            vx = 0.0                       # 落在死区里等于原地打滑，不如停
        return Intent(vx=vx, vy=0.0, yaw=float(np.clip(self.yaw, *LIMITS["yaw"])),
                      source=self.source, reason=self.reason,
                      confidence=self.confidence, ttl_s=self.ttl_s,
                      t_created=self.t_created, latency_ms=self.latency_ms)

    def expired(self) -> bool:
        return time.monotonic() >= self.t_created + self.ttl_s

    def to_json(self) -> dict:
        return {"vx": round(self.vx, 3), "vy": 0.0, "yaw": round(self.yaw, 3),
                "source": self.source, "reason": self.reason,
                "confidence": round(self.confidence, 2),
                "ttl_s": self.ttl_s, "latency_ms": round(self.latency_ms, 1)}


# --------------------------------------------------------------------------- #
# 规则档：色块检测
# --------------------------------------------------------------------------- #
COLOR_RANGES = {
    "red": [((0, 90, 60), (10, 255, 255)), ((170, 90, 60), (180, 255, 255))],
    "green": [((40, 70, 50), (85, 255, 255))],
    "blue": [((95, 90, 50), (135, 255, 255))],
}


def find_color_blob(rgb_bgr: np.ndarray, color: str, min_area: int = 120):
    """返回最大色块的 (cx, cy, w, h, area) 或 None。"""
    hsv = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in COLOR_RANGES[color]:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < min_area:
        return None
    x, y, w, h = cv2.boundingRect(c)
    return (x + w / 2.0, y + h / 2.0, w, h, area)


class RulePolicy:
    """看到目标色块 → 转向对准；居中且够近 → 停。

    只用一幅图，不依赖位姿，所以可以当"三档对照"的基线。
    """

    def __init__(self, target: str = "red", center_deadband: float = 0.06,
                 near_area_frac: float = 0.10):
        self.target = target
        self.center_deadband = center_deadband
        self.near_area_frac = near_area_frac

    def act(self, rgb: np.ndarray, depth_mm=None, pose=None, goal=None) -> Intent:
        t0 = time.perf_counter()
        h, w = rgb.shape[:2]
        blob = find_color_blob(rgb, self.target)
        if blob is None:
            return Intent(source="rule", reason=f"没看到{self.target}",
                          yaw=0.45, ttl_s=0.8)          # 原地慢转搜索
        cx, cy, bw, bh, area = blob
        off = (cx - w / 2.0) / (w / 2.0)               # -1..1
        area_frac = area / float(w * h)
        if abs(off) < self.center_deadband and area_frac > self.near_area_frac:
            vx, yaw = 0.0, 0.0
            reason = "已对准且够近，停"
        elif abs(off) < self.center_deadband:
            vx, yaw = 0.22, 0.0
            reason = f"已对准，前进 (面积 {area_frac:.3f})"
        else:
            vx, yaw = 0.0, float(np.clip(-1.2 * off, *LIMITS["yaw"]))
            reason = f"目标偏 {off:+.2f}，转向对准"
        it = Intent(vx=vx, yaw=yaw, source="rule", reason=reason, confidence=0.9,
                    ttl_s=0.8)
        it.latency_ms = (time.perf_counter() - t0) * 1e3
        return it.clamped()


# --------------------------------------------------------------------------- #
# VLM 档
# --------------------------------------------------------------------------- #
VLM_SYSTEM = """你是一只 25 cm 双足机器鸭的决策模块。只输出一个 JSON 对象，不要解释。
可用动作：vx 前进速度 0..0.25 m/s（0 表示停）；vy 恒为 0（不能横移）；
yaw 转向角速度 -0.6..0.6 rad/s（正为左转）。
规则：1) 前方 40 cm 内障碍则 vx=0，只允许原地转向；2) 目标在画面右给负 yaw，
左给正 yaw；3) 不确定就 vx=0；4) reason 不超过 20 字。
只输出：{"vx": <float>, "vy": 0.0, "yaw": <float>, "reason": "<文字>"}"""


class VLMHttpPolicy:
    """调用任何 OpenAI 兼容的视觉端点（vllm / OpenAI / 自建 Triton 都行）。"""

    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None, timeout: float = 8.0):
        self.base_url = (base_url or os.environ.get("VLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("VLM_API_KEY", "")
        self.model = model or os.environ.get("VLM_MODEL", "gpt-4o-mini")
        self.timeout = timeout
        self.last_latency = 0.0

    @property
    def available(self) -> bool:
        return bool(self.base_url)

    def _encode(self, rgb: np.ndarray) -> str:
        ok, buf = cv2.imencode(".jpg", rgb, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def act(self, rgb: np.ndarray, depth_mm=None, pose=None, goal: str | None = None) -> Intent:
        # 计入编码与推理耗时。板端仍按原始图像采集时刻做最后的有效期判断。
        started = time.monotonic()
        t0 = time.perf_counter()
        if not self.available:
            return Intent(source="vlm", reason="未配置 VLM_BASE_URL，兜底停", ttl_s=0.3)
        question = goal or "往哪走能到达目标？给出速度和转向。"
        if depth_mm is not None:
            near = np.nanmin(np.where(depth_mm > 0, depth_mm, np.nan)) if np.any(depth_mm > 0) else 0
            question += f"\n最近障碍距离约 {near / 1000.0:.2f} m。"
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 120,
            "messages": [
                {"role": "system", "content": VLM_SYSTEM},
                {"role": "user", "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{self._encode(rgb)}"}},
                ]},
            ],
        }
        try:
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json",
                         **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})},
                method="POST")
            with urllib.request.urlopen(req, timeout=min(self.timeout, MAX_TTL_S)) as resp:
                body = json.loads(resp.read().decode())
            text = body["choices"][0]["message"]["content"]
            it = parse_intent(text, source="vlm")
            it.t_created = started
            if it.expired():
                raise TimeoutError("VLM 返回时意图已过期")
        except (OSError, http.client.HTTPException, KeyError, IndexError, TypeError,
                ValueError, OverflowError) as exc:
            it = Intent(source="vlm", reason=f"VLM 失败: {type(exc).__name__}，兜底停", ttl_s=0.3)
        it.latency_ms = (time.perf_counter() - t0) * 1e3
        self.last_latency = it.latency_ms
        return it.clamped()


class MockVLM:
    """离线替身：用规则结果伪装成 VLM 输出，用来把整条链路跑通、量时延预算。

    不是"假装有 VLM"——它只用于接口/超时/限幅的回归测试，报告里必须标明 mock。
    """

    def __init__(self, target: str = "red", fake_latency_ms: float = 450.0):
        self.rule = RulePolicy(target=target)
        self.fake_latency = fake_latency_ms

    def act(self, rgb, depth_mm=None, pose=None, goal=None) -> Intent:
        t0 = time.perf_counter()
        base = self.rule.act(rgb, depth_mm, pose, goal)
        time.sleep(min(self.fake_latency / 1000.0, 0.05))     # 只模拟一点点，别拖慢回归
        return Intent(vx=base.vx, yaw=base.yaw, source="vlm(mock)",
                      reason=f"[mock] {base.reason}", confidence=0.5, ttl_s=1.0,
                      latency_ms=(time.perf_counter() - t0) * 1e3).clamped()


def parse_intent(text: str, source: str = "vlm") -> Intent:
    """从模型输出里抠 JSON（容忍 ```json 包裹和前后废话）。"""
    if not isinstance(text, str):
        raise ValueError("expected text content")
    s = text.strip()
    if "```" in s:
        s = s.split("```")[1]
        s = s[4:] if s.lower().startswith("json") else s
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        raise ValueError("no json object")
    obj = json.loads(s[i:j + 1])

    def number(name: str, default: float) -> float:
        value = obj.get(name, default)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"invalid {name}")
        return float(value)

    ttl = number("ttl_s", MAX_TTL_S)
    if not 0.0 < ttl <= MAX_TTL_S:
        raise ValueError("invalid ttl_s")
    if number("vy", 0.0) != 0.0:
        raise ValueError("lateral motion is unsupported")
    return Intent(vx=number("vx", 0.0), vy=0.0, yaw=number("yaw", 0.0),
                  source=source, reason=str(obj.get("reason", ""))[:40],
                  confidence=number("confidence", 0.5), ttl_s=ttl)


# --------------------------------------------------------------------------- #
# VLN 档：目标语义 → 子任务状态机
# --------------------------------------------------------------------------- #
class VLNPolicy:
    """把"走到 X"翻译成 搜索 → 对准 → 接近 → 到达 四段，局部动作交给下层。"""

    def __init__(self, goal: str, vlm=None, rule: RulePolicy | None = None,
                 arrive_area_frac: float = 0.12):
        self.goal = goal
        self.vlm = vlm
        self.rule = rule or RulePolicy(target="red")
        self.arrive_area_frac = arrive_area_frac
        self.state = "search"
        self.history: list[str] = []

    def act(self, rgb, depth_mm=None, pose=None, goal=None) -> Intent:
        h, w = rgb.shape[:2]
        blob = find_color_blob(rgb, self.rule.target)
        if blob is None:
            self.state = "search"
            if self.vlm is not None:
                it = self.vlm.act(rgb, depth_mm, pose, goal=self.goal)
                it.source = "vln"
                return it
            return Intent(source="vln", reason="搜索中：没看到目标", yaw=0.45, ttl_s=0.8).clamped()

        cx, cy, bw, bh, area = blob
        area_frac = area / float(w * h)
        off = (cx - w / 2.0) / (w / 2.0)
        if area_frac > self.arrive_area_frac:
            self.state = "arrive"
            it = Intent(source="vln", reason=f"到达（面积 {area_frac:.2f}）", ttl_s=MAX_TTL_S)
        elif abs(off) > self.rule.center_deadband:
            self.state = "align"
            it = Intent(source="vln", yaw=float(np.clip(-1.2 * off, -0.6, 0.6)),
                        reason=f"对准中 off={off:+.2f}", ttl_s=0.8)
        else:
            self.state = "approach"
            it = Intent(source="vln", vx=0.22, reason="接近目标", ttl_s=0.8)
        self.history.append(self.state)
        return it.clamped()
