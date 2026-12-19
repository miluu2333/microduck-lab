"""硬件/链路门面。

三种模式都不许直接碰硬件，一律通过 Platform 拿：
  * ServoLink  —— 舵机总线（1 Mbaud XL330），目前由 C 守护进程 servo_rt 持有
  * Policy     —— 50 Hz 平衡策略（61 → 14）
  * ImuSource  —— 躯干 IMU
  * Camera     —— 摄像头（视觉模式 / 推流）
  * Net        —— WiFi 状态与对端连接

为什么要有这一层：把"50 Hz 环到底跑在 C 进程里还是 Python 线程里"这件事
挡在模式代码之外。评估结论是**必须跑在 C 进程里**（GIL + 抖动），但模式代码
不应该因此知道这件事——它只管"我要一个 twist"。

NullPlatform 让整套 UI 和模式状态机在没有任何硬件的机器上也能跑起来，
PC 预览（tools/preview.py）就是靠它。
"""

from .types import Command, LinkState, Telemetry, Twist


class ServoLink:
    """舵机总线门面。

    实现者要保证的三件事（缺一个都不能上真机）：
      1. set_torque(False) 能在 20 ms 内真的松力矩 —— 急停的唯一有效手段；
      2. 目标写不进去时不阻塞、不拖周期（丢帧优于拖周期）；
      3. 反馈可读（61 维观测里 28 维是关节位置/速度）。
    """

    def open(self):
        raise NotImplementedError

    def close(self):
        raise NotImplementedError

    def set_torque(self, enable: bool):
        raise NotImplementedError

    def write_targets(self, targets):
        """targets: n 个关节目标（原始编码 0..4095 或 mrad，由实现约定）。"""
        raise NotImplementedError

    def read_state(self):
        """返回 (pos[n], vel[n])，不可用时返回 None。"""
        raise NotImplementedError

    @property
    def online(self) -> bool:
        raise NotImplementedError


class Policy:
    """50 Hz 平衡策略。输入 61 维观测，输出 14 维动作。"""

    def __call__(self, obs):
        raise NotImplementedError

    @property
    def name(self) -> str:
        raise NotImplementedError


class ImuSource:
    def read(self):
        """返回 (acc[3], gyro[3]) 或 None。"""
        raise NotImplementedError

    def close(self):
        pass


class Camera:
    def read(self):
        """返回一帧 maix.image.Image 或 None。"""
        raise NotImplementedError

    def close(self):
        pass


class Net:
    def ip(self) -> str:
        raise NotImplementedError

    def rssi(self) -> int:
        return 0


class Platform:
    """把上面这些拼起来。模式拿到的是一个 Platform，而不是一堆全局变量。"""

    def __init__(self, servo=None, policy=None, imu=None, camera=None, net=None):
        self.servo = servo
        self.policy = policy
        self.imu = imu
        self.camera = camera
        self.net = net

    # —— 生命周期 ——
    def open(self):
        for part in (self.servo, self.imu, self.camera):
            if part is not None and hasattr(part, "open"):
                part.open()
        return self

    def close(self):
        for part in (self.camera, self.imu, self.servo):
            if part is not None:
                try:
                    part.close()
                except Exception:      # 关闭失败不应盖掉真正的错误
                    pass

    # —— 急停：任何一层都要能停 ——
    def estop(self):
        """切断力矩。UI 上的红色按钮最终落到这里。"""
        if self.servo is not None:
            self.servo.set_torque(False)

    def telemetry(self) -> Telemetry:
        t = Telemetry()
        if self.servo is not None and self.servo.online:
            t.link = LinkState.ONLINE
        if self.net is not None:
            t.wifi_ip = self.net.ip()
        return t


# ---------------------------------------------------------------- Null 实现

class NullServo(ServoLink):
    """假总线：只记账，不发任何字节。"""

    def __init__(self, n=14):
        self.n = n
        self._torque = False
        self._targets = [2048] * n
        self._opened = False

    def open(self):
        self._opened = True

    def close(self):
        self._opened = False

    def set_torque(self, enable):
        self._torque = bool(enable)

    def write_targets(self, targets):
        self._targets = list(targets)

    def read_state(self):
        return [2048] * self.n, [0] * self.n

    @property
    def online(self):
        return self._opened

    @property
    def torque(self):
        return self._torque


class NullPolicy(Policy):
    name = "null"

    def __call__(self, obs):
        return [0.0] * 14


class NullNet(Net):
    def __init__(self, ip="192.0.2.10"):
        self._ip = ip

    def ip(self):
        return self._ip


class NullPlatform(Platform):
    """无硬件平台。UI 预览、模式状态机自测、CI 都用它。"""

    def __init__(self, n=14, ip="192.0.2.10"):
        super().__init__(servo=NullServo(n), policy=NullPolicy(), net=NullNet(ip))

    def telemetry(self):
        t = Telemetry()
        t.link = LinkState.ONLINE if self.servo.online else LinkState.OFFLINE
        t.servo_found = self.servo.n if self.servo.online else 0
        t.wifi_ip = self.net.ip()
        t.tick_ms_p50 = 11.0
        t.tick_ms_p99 = 12.4
        t.battery_v = 7.6
        return t


__all__ = ["ServoLink", "Policy", "ImuSource", "Camera", "Net", "Platform",
           "NullServo", "NullPolicy", "NullNet", "NullPlatform",
           "Command", "Twist"]
