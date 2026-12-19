"""增稳：IMU 姿态融合 + 姿态低通 + 旋转单应重投影。

为什么用"旋转单应"而不是光流稳像
--------------------------------
相机只做旋转时，同一世界方向在两帧的像素位置满足
    p_ref = K · R_ref^T · R_cur · K^-1 · p_cur
这正好是纯旋转的单应。鸭子走路时头部抖动以旋转为主（俯仰/偏航/横滚各 2–3°），
平移分量小，所以按旋转补偿能消掉大部分抖动，且不会像二维特征稳像那样引入
非刚性形变。平移引起的视差保留下来——这对下游 VLA 判断距离是有用的。
"""

from __future__ import annotations

import cv2
import numpy as np

from .types import Intrinsics, Pose, R_to_quat, quat_to_R, slerp


class AttitudeFilter:
    """陀螺积分 + 加速度计重力校正的互补滤波。

    输出相机→世界的旋转。加速度计只修 roll/pitch（不碰偏航，偏航靠陀螺，
    慢漂移由 ICP 的偏航增量在后面修正）。

    **门限很重要**：鸭子走路时头部上下起伏 ~9 mm @ 1.8 Hz，线性加速度可达 4–5 m/s²
    （半个 g），此时加速度计测到的"重力方向"能偏 25°。不加门限就会像 BNO085 那样
    在落脚前后把姿态拉歪——实测相对姿态误差 10.8°，门限后 <2°。
    所以只在 |‖a‖-g| 足够小时才信加速度计。
    """

    def __init__(self, accel_alpha: float = 0.02, tilt_gate: float = 1.5,
                 R0: np.ndarray | None = None):
        self.R = np.eye(3) if R0 is None else np.array(R0, dtype=np.float64).copy()
        self.alpha = accel_alpha
        self.tilt_gate = tilt_gate
        self.initialized = R0 is not None
        self.gated = 0
        self.total = 0

    def update(self, gyro: np.ndarray, accel: np.ndarray | None, dt: float) -> np.ndarray:
        w = np.asarray(gyro, dtype=np.float64)
        if np.linalg.norm(w) > 1e-12:
            self.R = self.R @ Pose.rotvec(w * dt)

        self.total += 1
        if accel is None:
            return self.R
        an = float(np.linalg.norm(accel))
        if an < 1e-3:
            return self.R
        # 动态加速度越大越不可信
        if abs(an - 9.81) > self.tilt_gate:
            self.gated += 1
            if self.initialized:
                return self.R

        up_meas = np.asarray(accel, dtype=np.float64) / an
        up_pred = self.R.T @ np.array([0.0, 0.0, 1.0])
        axis = np.cross(up_pred, up_meas)
        s = np.linalg.norm(axis)
        if s < 1e-9:
            return self.R
        ang = np.arctan2(s, float(up_pred @ up_meas))
        k = 1.0 if not self.initialized else self.alpha
        # 注意负号：(R·Rx)^T·e3 = Rx^T·up_pred，要让 up_pred 转到 up_meas，
        # body 系增量必须是 -ang。写成 +ang 会让姿态往反方向走，形成极限环。
        self.R = self.R @ Pose.rotvec(axis / s * (-ang * k))
        self.initialized = True
        return self.R


class PoseSmoother:
    """位姿一阶低通：旋转用 slerp，平移用指数平滑。

    alpha 按**时间**算，不是按帧：``alpha(dt) = 1 - exp(-dt/τ)``。
    固定"每帧 0.1"在帧间隔稳定时没问题，但实时链路会跳帧（40 fps 推流、PC 处理不过来），
    帧间 33 ms 和 66 ms 混着来，固定 alpha 等于时间常数在抖——实测跳帧时
    稳像残差从 5.5 °/s 涨到 16.6 °/s，就是这么来的。
    """

    def __init__(self, alpha_rot: float = 0.10, dt_nominal: float = 1 / 15.0,
                 alpha_t: float | None = None):
        self.alpha_rot = alpha_rot
        self.alpha_t = alpha_rot if alpha_t is None else alpha_t
        # 由"名义帧间隔下的 alpha"反推时间常数
        a = float(np.clip(alpha_rot, 1e-6, 1 - 1e-6))
        self.tau = -dt_nominal / np.log(1.0 - a)
        self.q = None
        self.t = None

    def alpha_for(self, dt: float) -> float:
        return float(1.0 - np.exp(-max(dt, 1e-6) / self.tau))

    def reset(self) -> None:
        self.q = None
        self.t = None

    def update(self, R: np.ndarray, t: np.ndarray,
               dt: float = 1 / 15.0) -> tuple[np.ndarray, np.ndarray]:
        q = R_to_quat(R)
        a = self.alpha_for(dt)
        if self.q is None:
            self.q = q
            self.t = np.array(t, dtype=np.float64)
        else:
            self.q = slerp(self.q, q, a)
            self.t = (1 - a) * self.t + a * np.asarray(t, dtype=np.float64)
        return quat_to_R(self.q), self.t


def rotation_homography(K: np.ndarray, R_cur: np.ndarray, R_ref: np.ndarray) -> np.ndarray:
    """把当前帧像素映射到参考姿态下的像素。"""
    return K @ (R_ref.T @ R_cur) @ np.linalg.inv(K)


def zoom_matrix(K: np.ndarray, zoom: float) -> np.ndarray:
    if abs(zoom - 1.0) < 1e-9:
        return np.eye(3)
    cx, cy = K[0, 2], K[1, 2]
    return np.array([[zoom, 0, cx * (1 - zoom)],
                     [0, zoom, cy * (1 - zoom)],
                     [0, 0, 1.0]])


class Stabilizer:
    """把 RGB（和深度）按"参考姿态"重投影，输出稳像后的画面。

    zoom>1 时先放大再裁同样的尺寸，避免旋转补偿后四周露黑边。
    """

    def __init__(self, intr: Intrinsics, alpha_rot: float = 0.10, zoom: float = 1.06,
                 border: str = "replicate", dt_nominal: float = 1 / 15.0):
        self.intr = intr
        self.smoother = PoseSmoother(alpha_rot=alpha_rot, dt_nominal=dt_nominal)
        self.K = intr.matrix()
        self.zoom = zoom_matrix(self.K, zoom)
        self.border = cv2.BORDER_REPLICATE if border == "replicate" else cv2.BORDER_CONSTANT
        self.R_ref: np.ndarray | None = None
        self.last_H = np.eye(3)

    def reset(self) -> None:
        self.smoother.reset()
        self.R_ref = None

    def process(self, rgb: np.ndarray, R_cur: np.ndarray,
                depth_m: np.ndarray | None = None, intr_depth: Intrinsics | None = None,
                dt: float = 1 / 15.0):
        """返回 (稳像后的 rgb, 稳像后的 depth 或 None, 补偿角(度))。"""
        R_ref, _ = self.smoother.update(R_cur, np.zeros(3), dt=dt)
        self.R_ref = R_ref
        H = self.zoom @ rotation_homography(self.K, R_cur, R_ref)
        self.last_H = H

        h, w = rgb.shape[:2]
        warped = cv2.warpPerspective(rgb, H, (w, h), flags=cv2.INTER_LINEAR,
                                     borderMode=self.border)
        comp_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(R_ref.T @ R_cur) - 1) / 2, -1, 1))))

        warped_d = None
        if depth_m is not None:
            Kd = intr_depth.matrix() if intr_depth is not None else self.K
            Kd_inv = np.linalg.inv(Kd)
            Hd = self.zoom @ (Kd @ (R_ref.T @ R_cur) @ Kd_inv)
            warped_d = cv2.warpPerspective(depth_m.astype(np.float32), Hd,
                                           (depth_m.shape[1], depth_m.shape[0]),
                                           flags=cv2.INTER_NEAREST,
                                           borderMode=cv2.BORDER_CONSTANT,
                                           borderValue=0.0)
        return warped, warped_d, comp_deg


def jitter_deg_per_s(R_seq: np.ndarray, dt: float) -> float:
    """一串旋转的角速度 RMS（deg/s），衡量抖动强度。"""
    if len(R_seq) < 2:
        return 0.0
    angs = []
    for a, b in zip(R_seq[:-1], R_seq[1:]):
        c = (np.trace(a.T @ b) - 1) / 2
        angs.append(np.rad2deg(np.arccos(np.clip(c, -1, 1))) / max(dt, 1e-6))
    return float(np.sqrt(np.mean(np.square(angs))))
