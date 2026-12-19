"""MicroDuck 控制核心：三种模式共用的数据结构。

设计要点（详见 06_MaixCAM/06_APP方案评估与UI设计.md）：
三种模式不是并列的三套控制律，而是**三个"指令源"**。它们都只产出同一个东西
——Twist（速度指令）+ 可选的头/身体姿态——真正走路的 50 Hz 平衡策略与舵机总线
是三者共享的底座，不随模式改变。
"""

from dataclasses import dataclass, field, replace
from enum import Enum
import math


class ModeId(str, Enum):
    """三种模式的稳定标识。UI、配置、日志都以它为准，不要用显示名做键。"""

    REMOTE = "remote"   # 遥控器 + 本地 RL 步态
    VLA = "vla"         # 推流 + WiFi + 电脑端 VLA/VLM 推理
    VISION = "vision"   # 板载视觉，站立时转头跟踪色块


class ModeState(str, Enum):
    """模式生命周期。ModeManager 只在这几个状态之间迁移。"""

    IDLE = "idle"           # 未激活
    STARTING = "starting"   # 自检/建链中，尚未接管指令
    ACTIVE = "active"       # 正在产出指令
    STOPPING = "stopping"   # 指令已归零，等待机器人站稳
    FAULT = "fault"         # 出错，需人工确认


class LinkState(str, Enum):
    OFFLINE = "offline"
    CONNECTING = "connecting"
    ONLINE = "online"
    DEGRADED = "degraded"


@dataclass(frozen=True)
class Twist:
    """速度指令：机体系下 vx 前、vy 左、wz 逆时针。单位 m/s 与 rad/s。

    这是三种模式唯一的公共输出。VLA 的 300 ms 延迟之所以可接受，正是因为它只
    需要给"往哪走"，而不用给"每个关节怎么动"。
    """

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0

    def clamped(self, vmax=0.30, wmax=1.20) -> "Twist":
        """硬限幅。所有模式产出后都要过这一关，UI 的摇杆也不例外。"""
        return Twist(_clamp(self.vx, -vmax, vmax),
                     _clamp(self.vy, -vmax, vmax),
                     _clamp(self.wz, -wmax, wmax))

    def scaled(self, k: float) -> "Twist":
        return Twist(self.vx * k, self.vy * k, self.wz * k)

    def is_zero(self, eps=1e-4) -> bool:
        return abs(self.vx) < eps and abs(self.vy) < eps and abs(self.wz) < eps

    def blended(self, other: "Twist", t: float) -> "Twist":
        """交接时用：t=0 完全是 self，t=1 完全是 other。"""
        t = _clamp(t, 0.0, 1.0)
        return Twist(self.vx + (other.vx - self.vx) * t,
                     self.vy + (other.vy - self.vy) * t,
                     self.wz + (other.wz - self.wz) * t)


@dataclass(frozen=True)
class Pose:
    """头/身体姿态指令。

    ⚠️ 布局必须与训练配置一致，**不要在这里猜**：官方 61 维观测里
    head_pose(4) + body_pose(6) 的分量顺序请对照
    `01_官方仓库/microduck_rl/src/mjlab_microduck/` 里的 obs term 定义，
    确认后再填进 `raw`。这里只保证"原样透传"，不做任何解释。
    """

    head: tuple = (0.0, 0.0, 0.0, 0.0)
    body: tuple = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Command:
    """一个 tick 的完整指令。"""

    twist: Twist = field(default_factory=Twist)
    pose: Pose = field(default_factory=Pose)
    source: str = "none"       # 谁给的，用于日志与仲裁排障
    seq: int = 0               # 单调递增，用于丢包/过期判定
    stamp: float = 0.0         # time.monotonic()

    def expired(self, now: float, ttl: float) -> bool:
        return (now - self.stamp) > ttl


@dataclass
class Telemetry:
    """UI 展示用的运行状态。由 Platform 汇总，UI 只读。"""

    link: LinkState = LinkState.OFFLINE
    tick_ms_p50: float = 0.0
    tick_ms_p99: float = 0.0
    late: int = 0
    skipped: int = 0
    servo_found: int = 0
    servo_expected: int = 14
    battery_v: float = 0.0
    wifi_ip: str = ""
    wifi_rssi: int = 0
    # 视觉/网络类模式专用
    frame_hz: float = 0.0
    latency_ms: float = 0.0
    error_px: float = 0.0      # 内置视觉的横向误差
    target_visible: bool = False
    note: str = ""

    def healthy(self) -> bool:
        return (self.link is LinkState.ONLINE
                and self.servo_found >= self.servo_expected
                and self.late <= 2)


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def clamp(v, lo, hi):
    return _clamp(v, lo, hi)


def lerp(a, b, t):
    return a + (b - a) * t


def wrap_angle(rad):
    """归一到 (-pi, pi]。视觉模式算横向误差时会用到。"""
    return math.atan2(math.sin(rad), math.cos(rad))


__all__ = ["ModeId", "ModeState", "LinkState", "Twist", "Pose", "Command",
           "Telemetry", "clamp", "lerp", "wrap_angle", "replace"]
