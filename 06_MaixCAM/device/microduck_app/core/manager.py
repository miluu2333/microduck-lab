"""模式仲裁：交接、安全、指令限幅。

三种模式共享同一个 50 Hz 底座，所以"切换模式"不是换个函数指针那么简单：
正在走的鸭子不能突然换指令源。交接顺序固定为

    旧模式 stop()  →  指令归零  →  等站稳（hold_s）  →  新模式 prepare/start

并且任何时刻都有一条不经过模式的**旁路**：急停。急停直接切力矩，不等仲裁。
"""

import time

from .modes import ControlMode
from .platform import Platform
from .types import Command, ModeId, ModeState, Telemetry, Twist


class SafetyLimits:
    """全局限幅。模式自己可以更保守，不可以更激进。"""

    def __init__(self, vmax=0.30, wmax=1.20, command_ttl=0.25):
        self.vmax = vmax
        self.wmax = wmax
        self.command_ttl = command_ttl   # 超过这么久没有新指令 → 强制回零


class ModeManager:
    """唯一持有"当前模式"的地方。UI 只调用 request()/estop()。"""

    def __init__(self, platform: Platform, modes: dict, limits: SafetyLimits = None,
                 hold_s: float = 0.6):
        self.platform = platform
        self.modes = modes
        self.limits = limits or SafetyLimits()
        self.hold_s = hold_s
        self.current: ControlMode = None
        self.pending: ControlMode = None
        self._hold_until = 0.0
        self._estopped = False
        self._last_cmd = Command()
        self._log = []

    # ---------------------------------------------------------------- 查询
    def available(self):
        """[(mode, missing_parts)]，UI 用它决定卡片是否可点。"""
        out = []
        for mode in self.modes.values():
            out.append((mode, mode.missing(self.platform)))
        return out

    def get(self, mode_id) -> ControlMode:
        return self.modes[mode_id]

    def state_of(self, mode_id) -> ModeState:
        mode = self.modes.get(mode_id)
        if mode is None:
            return ModeState.IDLE
        if self.current is mode:
            return mode.state
        if self.pending is mode:
            return ModeState.STARTING
        return ModeState.IDLE

    # ---------------------------------------------------------------- 切换
    def request(self, mode_id) -> bool:
        """请求切到某个模式。返回是否被接受（缺件/急停中会被拒）。"""
        mode = self.modes.get(mode_id)
        if mode is None:
            return False
        if self._estopped:
            self._note("急停中，先解除急停")
            return False
        gaps = mode.missing(self.platform)
        if gaps:
            self._note(f"缺少部件：{'、'.join(gaps)}")
            return False
        if self.current is mode and self.pending is None:
            return True

        # 1) 旧模式交出指令源
        if self.current is not None:
            self._safe_stop(self.current)
        self.current = None

        # 2) 新模式建链（此阶段不许动舵机）
        try:
            mode.prepare(self.platform)
        except Exception as error:      # noqa: BLE001 - 建链失败必须能恢复
            mode.state = ModeState.FAULT
            self._note(f"{mode.title} 启动失败：{error}")
            self.pending = None
            return False

        # 3) 归零保持一段时间，等机器人站稳再接管
        self.pending = mode
        self._hold_until = time.monotonic() + self.hold_s
        return True

    def release(self):
        """退回待机：当前模式停止，指令归零。"""
        if self.current is not None:
            self._safe_stop(self.current)
        self.current = None
        self.pending = None

    def _safe_stop(self, mode: ControlMode):
        try:
            mode.stop()
        except Exception as error:      # noqa: BLE001
            self._note(f"{mode.title} 停止异常：{error}")
        mode.state = ModeState.IDLE

    # ---------------------------------------------------------------- 急停
    def estop(self):
        """切力矩 + 冻结模式。优先级高于一切，且不经过模式。"""
        self._estopped = True
        if self.current is not None:
            self._safe_stop(self.current)
            self.current = None
        self.pending = None
        self.platform.estop()
        self._note("已急停：力矩已切断")

    def clear_estop(self):
        self._estopped = False
        self._note("急停已解除")

    @property
    def estopped(self) -> bool:
        return self._estopped

    # ---------------------------------------------------------------- 每帧
    def update(self, now: float, dt: float) -> Command:
        if self._estopped:
            self._last_cmd = Command(source="estop", stamp=now)
            return self._last_cmd

        if self.pending is not None:
            if now < self._hold_until:
                self._last_cmd = Command(source="handover", stamp=now)
                return self._last_cmd
            mode = self.pending
            self.pending = None
            try:
                mode.start()
                self.current = mode
                self._note(f"{mode.title} 已接管")
            except Exception as error:  # noqa: BLE001
                mode.state = ModeState.FAULT
                self._note(f"{mode.title} 接管失败：{error}")
                self._last_cmd = Command(source="fault", stamp=now)
                return self._last_cmd

        if self.current is None:
            self._last_cmd = Command(source="idle", stamp=now)
            return self._last_cmd

        try:
            cmd = self.current.update(now, dt)
        except Exception as error:      # noqa: BLE001
            self._note(f"{self.current.title} 运行异常：{error}")
            self._safe_stop(self.current)
            self.current = None
            self._last_cmd = Command(source="fault", stamp=now)
            return self._last_cmd

        # 统一限幅：模式无权绕过
        cmd = Command(twist=cmd.twist.clamped(self.limits.vmax, self.limits.wmax),
                      pose=cmd.pose, source=cmd.source, seq=cmd.seq, stamp=now)
        self._last_cmd = cmd
        return cmd

    def telemetry(self) -> Telemetry:
        t = self.platform.telemetry()
        if self.current is not None:
            own = self.current.describe()
            t.error_px = own.error_px or t.error_px
            t.target_visible = own.target_visible
            t.frame_hz = own.frame_hz or t.frame_hz
            t.latency_ms = own.latency_ms or t.latency_ms
            if own.link.value != "offline":
                t.link = own.link
            t.note = own.note or t.note
        elif self.pending is not None:
            t.note = "交接中：指令归零，等待站稳"
        return t

    # ---------------------------------------------------------------- 日志
    def _note(self, text: str):
        self._log.append((time.monotonic(), text))
        del self._log[:-40]

    @property
    def last_note(self) -> str:
        return self._log[-1][1] if self._log else ""

    @property
    def last_command(self) -> Command:
        return self._last_cmd


__all__ = ["ModeManager", "SafetyLimits"]
