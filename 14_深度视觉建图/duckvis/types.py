"""基础数据结构：内参、位姿、帧。

约定
----
* 世界坐标系：x/y 为地面平面，**z 轴向上**，单位米。
* 相机坐标系：**OpenCV 约定**（x 右、y 下、z 前）。深度是沿光轴的距离。
* 深度图单位 **毫米**（uint16），与 ToF100 模组原生输出一致；0 或 0xFFFF 视为无效。
* 旋转矩阵 R 把相机坐标映射到世界坐标：p_world = R @ p_cam + t。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ToF / 深度图里的无效值
DEPTH_INVALID = (0, 65535)


@dataclass(frozen=True)
class Intrinsics:
    """针孔内参。w/h 是该路图像的分辨率。"""

    fx: float
    fy: float
    cx: float
    cy: float
    w: int
    h: int

    @staticmethod
    def from_fov(w: int, h: int, fov_deg: float, fov_axis: str = "h") -> "Intrinsics":
        """按视场角生成内参（fx=fy，方像素）。fov_axis 指定这个角是水平还是垂直。"""
        if fov_axis == "h":
            fx = (w / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)
        else:
            fx = (h / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)
        fy = fx
        return Intrinsics(fx, fy, (w - 1) / 2.0, (h - 1) / 2.0, w, h)

    @staticmethod
    def from_fov_xy(w: int, h: int, fov_h_deg: float, fov_v_deg: float) -> "Intrinsics":
        """水平/垂直视场角分开给（ToF 常见：63°×63° 或 45°×45°）。"""
        fx = (w / 2.0) / np.tan(np.deg2rad(fov_h_deg) / 2.0)
        fy = (h / 2.0) / np.tan(np.deg2rad(fov_v_deg) / 2.0)
        return Intrinsics(fx, fy, (w - 1) / 2.0, (h - 1) / 2.0, w, h)

    def scaled(self, w: int, h: int) -> "Intrinsics":
        sx = w / self.w
        sy = h / self.h
        return Intrinsics(self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy, w, h)

    def matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def pixel_grid(self) -> tuple[np.ndarray, np.ndarray]:
        """返回 (u, v) 网格，形状 (h, w)。"""
        u, v = np.meshgrid(
            np.arange(self.w, dtype=np.float64),
            np.arange(self.h, dtype=np.float64),
        )
        return u, v

    def rays(self) -> np.ndarray:
        """每个像素在相机坐标系下的单位方向，形状 (h, w, 3)。"""
        u, v = self.pixel_grid()
        x = (u - self.cx) / self.fx
        y = (v - self.cy) / self.fy
        d = np.stack([x, y, np.ones_like(x)], axis=-1)
        return d / np.linalg.norm(d, axis=-1, keepdims=True)


@dataclass
class Pose:
    """刚体变换 p_world = R @ p_cam + t。"""

    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @staticmethod
    def identity() -> "Pose":
        return Pose(np.eye(3), np.zeros(3))

    def copy(self) -> "Pose":
        return Pose(self.R.copy(), self.t.copy())

    def compose(self, other: "Pose") -> "Pose":
        """self ∘ other：先 other 再 self。"""
        return Pose(self.R @ other.R, self.R @ other.t + self.t)

    def inverse(self) -> "Pose":
        Rt = self.R.T
        return Pose(Rt, -Rt @ self.t)

    def transform(self, pts: np.ndarray) -> np.ndarray:
        """(N,3) 点从相机系变换到世界系。"""
        return pts @ self.R.T + self.t

    def rotation_angle_deg(self) -> float:
        """相对单位旋转的角度，用于抖动统计。"""
        c = (np.trace(self.R) - 1.0) / 2.0
        return float(np.rad2deg(np.arccos(np.clip(c, -1.0, 1.0))))

    def to_matrix(self) -> np.ndarray:
        M = np.eye(4)
        M[:3, :3] = self.R
        M[:3, 3] = self.t
        return M

    @staticmethod
    def from_matrix(M: np.ndarray) -> "Pose":
        return Pose(M[:3, :3].copy(), M[:3, 3].copy())

    @staticmethod
    def from_rpy(roll: float, pitch: float, yaw: float) -> "Pose":
        """欧拉角（弧度）→ 旋转。顺序：先 yaw(Z) 再 pitch(Y) 再 roll(X)。
        这是相机机体系到世界系的旋转；相机 z 朝前、y 朝下。"""
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        return Pose(Rz @ Ry @ Rx, np.zeros(3))

    def rpy(self) -> tuple[float, float, float]:
        """旋转 → (roll, pitch, yaw)，与 look_at 互逆。

        R 的列是 [right, down, fwd]；yaw 由 right 的水平分量定，pitch 由 fwd 的
        z 分量定，roll 是 down 相对"无横滚基准"的转角。
        """
        R = self.R
        fwd = R[:, 2]
        pitch = float(np.arcsin(np.clip(fwd[2], -1.0, 1.0)))
        yaw = float(np.arctan2(fwd[1], fwd[0]))
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        nom_right = np.array([sy, -cy, 0.0])
        nom_down = np.array([sp * cy, sp * sy, -cp])
        d = R[:, 1]
        roll = float(np.arctan2(float(d @ nom_right), float(d @ nom_down)))
        return roll, pitch, yaw

    @staticmethod
    def look_at(pos, yaw: float, pitch: float, roll: float = 0.0) -> "Pose":
        """由位置 + 朝向(m/f)构造相机位姿。

        yaw/pitch/roll 是**相机光轴**的姿态：yaw=0 时朝世界 +x，pitch>0 抬头。
        相机坐标系遵循 OpenCV（x 右、y 下、z 前）。
        """
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        fwd = np.array([cp * cy, cp * sy, sp])
        right = np.array([sy, -cy, 0.0])
        down = np.cross(fwd, right)
        if roll:
            cr, sr = np.cos(roll), np.sin(roll)
            right, down = cr * right - sr * down, sr * right + cr * down
        R = np.column_stack([right, down, fwd])
        return Pose(R, np.asarray(pos, dtype=np.float64).copy())

    @staticmethod
    def rotvec(omega: np.ndarray) -> np.ndarray:
        """旋转向量 → 旋转矩阵（Rodrigues）。"""
        th = float(np.linalg.norm(omega))
        if th < 1e-12:
            return np.eye(3)
        k = omega / th
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


@dataclass
class Frame:
    """一帧完整的传感器数据。"""

    ts: float                                   # 秒，单调时钟
    rgb: np.ndarray                             # (H, W, 3) uint8
    depth_mm: np.ndarray                        # (h, w) uint16
    intr_rgb: Intrinsics
    intr_depth: Intrinsics
    gyro: np.ndarray = field(default_factory=lambda: np.zeros(3))    # rad/s，机体系
    accel: np.ndarray = field(default_factory=lambda: np.zeros(3))   # m/s^2，机体系
    seq: int = 0
    gt_pose: Pose | None = None                 # 仅仿真/回放有真值
    arrival: float | None = None                # 收到该帧的本地单调时刻（实时链路测时延用）
    discontinuity: bool = False                 # 重连后的第一帧：时间戳不连续，别拿它做增量
    body_vel: np.ndarray | None = None          # 机体系速度 (vx 右, vy 下, vz 前) m/s，底盘上报

    def depth_m(self) -> np.ndarray:
        d = self.depth_mm.astype(np.float32) / 1000.0
        d[self.depth_mm == 0] = np.nan
        d[self.depth_mm == 65535] = np.nan
        return d


def slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """球面线性插值（wxyz）。用于姿态一阶低通，避免欧拉角奇异。"""
    d = float(np.dot(q0, q1))
    if d < 0.0:
        q1 = -q1
        d = -d
    if d > 0.9995:
        q = q0 + alpha * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(np.clip(d, -1.0, 1.0))
    s0 = np.sin((1.0 - alpha) * th) / np.sin(th)
    s1 = np.sin(alpha * th) / np.sin(th)
    return s0 * q0 + s1 * q1


def rot_angle(R: np.ndarray) -> float:
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def quat_to_R(q: np.ndarray) -> np.ndarray:
    """wxyz 四元数 → 旋转矩阵。"""
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y)],
            [s * (x * y + w * z), 1 - s * (x * x + z * z), s * (y * z - w * x)],
            [s * (x * z - w * y), s * (y * z + w * x), 1 - s * (x * x + y * y)],
        ]
    )


def R_to_quat(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 → wxyz 四元数。"""
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)
