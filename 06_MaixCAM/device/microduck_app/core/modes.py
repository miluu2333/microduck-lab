"""三种模式的接口层。

**这里是"预留接口"的落点。** 每个模式只实现 4 个方法：

    prepare(platform)  -> None     建链/自检，可慢，不许动舵机
    start()            -> None     接管指令源
    update(now, dt)    -> Command  每帧调用一次，产出 twist
    stop()             -> None     交出指令源，必须把 twist 归零

模式**不允许**做的事（由 ModeManager 强制）：
  * 直接写舵机 / 直接调策略 —— 只能通过 Command 让底座去执行；
  * 自己切模式 —— 交接（归零 → 等站稳 → 接管）由 ModeManager 做；
  * 绕过限幅 —— Command 出去前统一 clamp。

三个模式目前都是"骨架 + 可运行的降级实现"：接口、数据契约、状态机、安全边界
已经定死并可跑；真正干活的部分留了明确的 TODO 桩，桩里写清了要接什么、已经
验证过什么、还差什么。这样后续填实现时不需要再改 UI 和仲裁。
"""

import math
import time

from .platform import Platform
from .types import (Command, LinkState, ModeId, ModeState, Pose, Telemetry,
                    Twist, clamp, wrap_angle)


class ControlMode:
    """模式基类。"""

    id: ModeId = None
    title: str = ""
    subtitle: str = ""
    accent: tuple = (255, 200, 61)
    #: 该模式需要 Platform 的哪些部件，ModeManager 用它做启动前检查
    requires: tuple = ()

    def __init__(self):
        self.state = ModeState.IDLE
        self.platform: Platform = None
        self._seq = 0
        self._note = ""

    # —— 子类实现 ——
    def prepare(self, platform: Platform):
        """建链与自检。此阶段**不得**给舵机发任何目标。"""
        raise NotImplementedError

    def start(self):
        raise NotImplementedError

    def update(self, now: float, dt: float) -> Command:
        raise NotImplementedError

    def stop(self):
        raise NotImplementedError

    # —— 公共工具 ——
    def _emit(self, twist: Twist, now: float, pose: Pose = None) -> Command:
        self._seq += 1
        return Command(twist=twist, pose=pose or Pose(),
                       source=self.id.value, seq=self._seq, stamp=now)

    def note(self, text: str):
        """给 UI 的一行说明（"等待电脑端连接…"之类）。"""
        self._note = text

    def describe(self) -> Telemetry:
        """模式自报状态，UI 合并进总遥测。"""
        t = Telemetry(note=self._note)
        return t

    def missing(self, platform: Platform):
        """返回缺失部件名列表；空表示齐备。"""
        gaps = []
        for name in self.requires:
            if getattr(platform, name, None) is None:
                gaps.append(name)
        return gaps


# =====================================================================
# 模式 1：遥控器 + 本地 RL 步态
# =====================================================================
class RemoteMode(ControlMode):
    """遥控指令 + 板上 50 Hz 平衡策略。

    评估结论：这是**底座本身**，另外两个模式都是它的"指令源替换"。所以它的
    优先级最高、最先做，且它的接口决定了另外两个模式能有多简单。

    指令从哪来（CommandSource，可插拔）：
      * TouchJoystick  —— 触摸屏虚拟摇杆（默认，APP 内闭环，零延迟）
      * HttpRemote     —— 手机/电脑网页摇杆，走 WiFi（bench 里已有 HTTP 服务）
      * SerialRc       —— 实体遥控接收机走 UART（需要额外硬件）

    策略侧已验证（2026-12-05 板端实测，UART 回环 + 假回包）：
      native libvelstand.so 单次推理 p50 1.67 ms / p99 1.96 ms，
      50 Hz 整 tick p50 11.0 ms / p99 11.3 ms，late 1 / 750。
    换成 numpy 是 3.9 ms / 13.1 ms，也能跑但余量小得多。
    ⚠️ 以上全部是回环数据，**真舵机、真实回包、真实负载还没跑过**。
    """

    id = ModeId.REMOTE
    title = "遥控行走"
    subtitle = "摇杆指令 · 本地 RL 步态"
    accent = (255, 200, 61)
    requires = ("servo", "policy")

    def __init__(self, source=None):
        super().__init__()
        self.source = source or TouchJoystick()
        self.speed_scale = 1.0
        self.head_yaw = 0.0

    def prepare(self, platform):
        self.platform = platform
        self.source.attach(platform)
        self.note("摇杆就绪")
        self.state = ModeState.STARTING

    def start(self):
        self.source.reset()
        self.state = ModeState.ACTIVE
        self.note("摇杆控制中")

    def update(self, now, dt):
        twist = self.source.poll(now, dt).scaled(self.speed_scale)
        self.head_yaw = clamp(self.head_yaw, -0.6, 0.6)
        # head_pose 的分量顺序必须对照训练配置，详见 core/types.py 的 Pose 说明
        pose = Pose(head=(0.0, 0.0, 0.0, 0.0), body=(0.0,) * 6)
        return self._emit(twist, now, pose)

    def stop(self):
        self.source.reset()
        self.state = ModeState.IDLE
        self.note("已停止")


class TouchJoystick:
    """触摸屏虚拟摇杆。UI 把触摸事件喂进来，这里只做换算。

    归一化：x/y ∈ [-1, 1]，y 向上为正（前进）。死区 8%，避免手指抖动让鸭子蹭。
    """

    DEADZONE = 0.08

    def __init__(self, vmax=0.25, wmax=1.0):
        self.vmax = vmax
        self.wmax = wmax
        self.x = 0.0
        self.y = 0.0
        self.active = False

    def attach(self, platform):
        self.platform = platform

    def set(self, x, y, active=True):
        self.x, self.y, self.active = x, y, active

    def reset(self):
        self.x = self.y = 0.0
        self.active = False

    def poll(self, now, dt) -> Twist:
        if not self.active:
            return Twist()
        mag = math.hypot(self.x, self.y)
        if mag < self.DEADZONE:
            return Twist()
        # 死区外重映射到 0..1，保证低速可控
        k = (mag - self.DEADZONE) / (1.0 - self.DEADZONE) / mag
        return Twist(vx=self.y * k * self.vmax,
                     vy=0.0,                      # 侧移先不放开，双足小步幅容易翻
                     wz=-self.x * k * self.wmax)


class HttpRemote:
    """网页/手机摇杆指令源（预留）。

    复用 bench 里已经跑通的那套 HTTP 服务（`/state.json` + POST `/intent`），
    只需要把 intent 从 turn_left/right/stop 扩成连续量。延迟 3–10 ms（同网段），
    对"人给速度指令"完全够用。

    TODO(实现)：起一个 ThreadingHTTPServer，收 `POST /twist {"vx":..,"vy":..,"wz":..}`，
    带 seq 与时间戳；超过 300 ms 没新包就当作松手（回零），不要沿用旧值。
    """

    def attach(self, platform):
        self.platform = platform

    def reset(self):
        pass

    def poll(self, now, dt) -> Twist:
        return Twist()


class SerialRc:
    """实体遥控接收机（预留）。

    TODO(实现)：接收机输出一般走 PPM 或 SBUS。MaixCAM 没有现成解码，
    最省事是让 ESP32-S3 桥顺手解出来，随状态帧一起回传（它本来就在跑）。
    """

    def attach(self, platform):
        self.platform = platform

    def reset(self):
        pass

    def poll(self, now, dt) -> Twist:
        return Twist()


# =====================================================================
# 模式 2：推流 + WiFi + 电脑端 VLA/VLM
# =====================================================================
class VlaMode(ControlMode):
    """MaxiCAM 推流 → 电脑推理 → 回传高层意图。

    评估结论（关键，别再走弯路）：
      * 板端**只出高层意图**，不出关节角。VLM 实测 1.5–3.2 s、SmolVLA 415 ms，
        跨 WiFi 再加 20–350 ms。任何"逐帧关节目标"的设计在 300 ms 上都会废掉。
      * 现有 bench 的 intent 只有 turn_left/turn_right/stop，粒度太粗，
        建议扩成"速度指令 + 持续时长"，并保留 seq/时间戳做过期丢弃。
      * ⚠️ SmolVLA smoke 输出的动作是 `[1, 50, 6]`（6 维 × 50 步），
        **不是** MicroDuck 的 14 关节动作空间。接真模型前必须先解决这个映射，
        否则会拿一个别的机器人的动作直接喂给鸭子。
      * 推流分辨率固定 320×240，实测 5 Hz MJPEG 下 50 Hz 环 p50 13.2 ms、late ≤5，
        但那些数据是**把 launcher/settings 全部 SIGSTOP 之后**测的。
        加上本 APP 的 UI 渲染后必须重测，见 UI 的降帧策略。

    数据契约（建议直接沿用 bench 里已验证的形式）：
      上行  GET  /video.mjpg?hz=5      MJPEG，320×240
            GET  /state.json           {time_ms, q[14], dq[14], gyro[3], quat[4]}
      下行  POST /intent               {"seq":int, "vx":.., "vy":.., "wz":.., "ttl_ms":..}
            → {"seq":.., "ack":true}
      失效判定：超过 ttl_ms（默认 400 ms）没有新意图 → 回零并提示，不沿用旧值。
    """

    id = ModeId.VLA
    title = "电脑 VLA"
    subtitle = "推流 + WiFi · 远端推理"
    accent = (129, 161, 255)
    requires = ("servo", "policy", "net")

    DEFAULT_TTL = 0.40

    def __init__(self, client=None, ttl=DEFAULT_TTL):
        super().__init__()
        self.client = client
        self.ttl = ttl
        self._last = None
        self._last_stamp = 0.0
        self._link = LinkState.OFFLINE
        self._latency_ms = 0.0
        self._frame_hz = 0.0

    def prepare(self, platform):
        self.platform = platform
        if self.client is None:
            self.note("未配置电脑端地址")
            self.state = ModeState.FAULT
            raise RuntimeError("VlaMode 需要一个 client（见 VLARemoteClient）")
        self.client.attach(platform)
        self._link = LinkState.CONNECTING
        self.note("正在连接电脑端…")
        self.state = ModeState.STARTING

    def start(self):
        self._last = None
        self.state = ModeState.ACTIVE
        self.note("等待远端意图")

    def update(self, now, dt):
        packet = self.client.poll(now)
        if packet is None:
            self._link = LinkState.CONNECTING
            self.note("等待电脑端意图…")
            return self._emit(Twist(), now)
        twist, stamp, latency = packet
        self._link = LinkState.ONLINE
        self._latency_ms = latency
        self._frame_hz = self.client.frame_hz
        if now - stamp > self.ttl:
            # 过期意图一律丢弃：让鸭子按旧指令继续走比让它停下危险得多
            self.note("意图已过期，回零")
            return self._emit(Twist(), now)
        self.note("远端控制中")
        return self._emit(twist, now)

    def stop(self):
        self._last = None
        self._link = LinkState.OFFLINE
        self.state = ModeState.IDLE
        self.note("已断开")

    def describe(self):
        t = super().describe()
        t.link = self._link
        t.latency_ms = self._latency_ms
        t.frame_hz = self._frame_hz
        return t


class VLARemoteClient:
    """电脑端 VLA 客户端（预留）。

    已有的可复用件（都在 06_MaixCAM/device/bench 与 cloud 下，且已实测）：
      * `maixcam_web_stream.py` 的 MJPEG + /state.json 服务端
      * `maixcam_multimodal.py` 的 BoardBench（相机 + 策略 + 状态快照）
      * `cloud/vla_server.py` 的 WebSocket 动作块协议（含 estop / hold 兜底）
      * `protocol.py` 的上下行二进制协议

    TODO(实现)：
      1. 起 HTTP 服务（推流 + 状态），端口从配置读；
      2. 后台线程收 POST /intent，校验 seq 单调、字段范围、时间戳；
      3. poll() 返回 (Twist, stamp, latency_ms)，无新包返回 None；
      4. 连接断开/超时 → 置 LinkState.DEGRADED，由 ModeManager 决定是否停机。
    """

    def __init__(self, host="", port=8765):
        self.host = host
        self.port = port
        self.frame_hz = 0.0

    def attach(self, platform):
        self.platform = platform

    def poll(self, now):
        return None


# =====================================================================
# 模式 3：板载 C++ 视觉程序
# =====================================================================
class VisionMode(ControlMode):
    """Stationary red-target tracking for callers of the original mode registry."""

    id = ModeId.VISION
    title = "色块跟踪"
    subtitle = "原地站立 · 鸭头跟随色块"
    accent = (52, 211, 153)
    requires = ("servo", "policy", "camera")

    def __init__(self, detector=None):
        super().__init__()
        self.detector = detector
        from head_tracking import HeadTracker

        self.head = HeadTracker()
        self._width = 160
        self._err = 0.0
        self._visible = False

    def prepare(self, platform):
        if self.detector is None:
            raise RuntimeError("VisionMode requires a detector")
        self.detector.attach(platform)
        self.detector.start()
        self.state = ModeState.STARTING

    def start(self):
        from head_tracking import HeadTracker

        self.head = HeadTracker()
        self.state = ModeState.ACTIVE

    def update(self, now, dt):
        reading = self.detector.latest(now)
        self._visible = bool(reading and reading.visible and 0 <= now - reading.stamp < self.head.ttl)
        if self._visible:
            self._err = reading.error_px
            self.head.update(reading.stamp, self._err / ((self._width - 1) / 2), 0.0, now)
        self.note("色块跟踪中" if self._visible else "等待色块")
        return self._emit(Twist(), now, pose=self.head.pose(now))

    def stop(self):
        if self.detector is not None:
            self.detector.stop()
        self.state = ModeState.IDLE

    def describe(self):
        t = super().describe()
        t.error_px = self._err
        t.target_visible = self._visible
        t.frame_hz = self.detector.frame_hz if self.detector is not None else 0
        return t


class VisualReading:
    """一帧视觉结果。detector 每帧产出一个，模式只读最新值。"""

    __slots__ = ("error_px", "scale", "visible", "stamp")

    def __init__(self, error_px=0.0, scale=0.0, visible=False, stamp=0.0):
        self.error_px = error_px
        self.scale = scale
        self.visible = visible
        self.stamp = stamp


class VisualErrorDetector:
    """视觉误差检测器（预留）。

    必须在**独立线程**里跑，latest() 立即返回，绝不阻塞 50 Hz 环。

    TODO(实现)：
      1. 线程内循环：camera.read() → maix.image 算子 → VisualReading；
         相机 320×240，目标帧率 15–20 Hz（别贪，CPU 要留给 50 Hz 环）；
      2. 检测算子按目标类型选：
           色块   find_blobs(thresholds=[[l_min,l_max,a_min,a_max,b_min,b_max]])
           直线   find_lines() / find_line_segments()（巡线）
           标签   find_apriltags()（定位最稳，可直接给出位姿）
      3. 只保留最新一帧结果（用锁或单槽交换），不要排队——排队 = 延迟；
      4. latest(now) 里如果结果比 now 老 0.25 s，视为不可见。
    """

    def __init__(self, camera=None, target_hz=15.0):
        self.camera = camera
        self.target_hz = target_hz
        self.frame_hz = 0.0
        self._latest = None
        self._thread = None
        self._running = False

    def attach(self, platform):
        self.platform = platform
        if self.camera is None:
            self.camera = platform.camera

    def start(self):
        self._running = True

    def stop(self):
        self._running = False

    def latest(self, now):
        return self._latest

    def publish(self, reading: VisualReading):
        """供检测线程调用。"""
        self._latest = reading


# =====================================================================
# 注册表
# =====================================================================
def build_modes(platform=None, vla_client=None, detector=None, joystick=None):
    """返回 {ModeId: ControlMode}。

    UI 只认这个字典，不硬编码模式列表——以后加第四种模式（例如下棋、踢球）
    只需要在这里加一行 + 一个卡片。
    """
    modes = {
        ModeId.REMOTE: RemoteMode(source=joystick),
        ModeId.VLA: VlaMode(client=vla_client),
        ModeId.VISION: VisionMode(detector=detector),
    }
    return modes


__all__ = ["ControlMode", "RemoteMode", "TouchJoystick", "HttpRemote", "SerialRc",
           "VlaMode", "VLARemoteClient", "VisionMode", "VisualReading",
           "VisualErrorDetector", "build_modes"]
