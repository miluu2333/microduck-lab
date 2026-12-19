"""总装：一帧进，位姿/稳像图/2D 栅格/3D 点云/指标 出。"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import depth as D
from . import metrics as M
from .icp import ICPResult, _log_rot, correlative_shift, gyro_delta, icp_point_to_plane
from .map2d import OccupancyGrid
from .map3d import VoxelMap
from .stabilize import AttitudeFilter, Stabilizer
from .types import Frame, Intrinsics, Pose


@dataclass
class PipelineConfig:
    stabilize: bool = True
    alpha_rot: float = 0.10          # 姿态低通系数，越小越稳越滞后
    zoom: float = 1.06               # 稳像放大倍数，压掉边缘黑边
    cloud_stride: int = 2            # 点云抽样步长（100×100 → 50×50）
    cloud_max_points: int = 2500
    icp_max_iter: int = 12
    icp_dist_start: float = 0.35
    icp_dist_min: float = 0.06
    prior_weight_t: float = 0.2      # 平移先验强度（分轴系数见 prior_weight_vec）
    prior_weight_vec: tuple[float, float, float] = (1.0, 0.3, 0.03)
    sparse_cloud_points: int = 700   # 点云少于这个数视为"几何不足"
    sparse_forward_prior: float = 1.0  # 几何不足时前进方向的先验权重（靠底盘速度撑住）
    prior_weight_r: float = 3.0      # 旋转先验（陀螺）权重
    prior_mode: str = "body"         # "body"=机体运动学先验；"zero"/"cv"=旧模式
    rotation_source: str = "imu"     # "imu"=姿态只信 IMU，ICP 只解平移；"icp"=全部交给 ICP
    cmd_speed: float | None = None   # 机体前进速度先验（m/s），实时由速度意图给
    use_body_vel: bool = True        # 帧里带 body_vel 时优先用它（底盘上报，比常量准）
    # --- 高度（垂直漂移）修正 ---
    # 实测：绕岛一圈后水平误差只有 3 cm，垂直却漂了 37 cm——ATE 全被 z 撑大了。
    # 修正方式是把**地面平面钉到 z=0**（室内建图的常规做法）：
    # 注意不能写 "camera_height - 实测高度"，那个量对位姿的 z 偏移是不变的
    # （点云跟着位姿一起漂），等于白加噪声——第一版就是这么错的。
    height_fix: bool = True
    camera_height: float = 0.32      # 相机离地高度（只用于初始位姿，实机要量）
    height_fix_alpha: float = 0.15   # 每帧修正比例
    # --- 回环（实验性，默认关） ---
    # 现在的实现：关键帧 + 路径长度门限 + 2D 互相关粗配准 + ICP 精修。
    # 合成数据上**没跑通**：绕回起点时两帧朝向差 90°、视野只重叠一半，
    # 互相关峰值落在搜索边界（dx,dy 都是边界值），ICP 随后掉到 12% 内点。
    # 门限放松会退化成"把上一个关键帧当回环"（实测 17 条假回环，地图反而更糊）。
    # 正确做法是 2D 栅格上的多假设搜索（含朝向），留给下一轮，别拿它当已完成功能。
    loop_closure: bool = False
    keyframe_dist: float = 0.6       # 走过这么远建一个关键帧（米）
    loop_radius: float = 0.9         # 与旧关键帧距离小于这个值才算候选（米）
    loop_min_gap: int = 240          # 至少隔这么多帧（16 s）
    loop_max_correction: float = 1.0 # 单次回环允许的最大修正（米），超了判为误匹配
    loop_min_correction: float = 0.15  # 优化后整体位移小于这个值就不动地图（噪声级）
    max_records: int = 3000          # 最多缓存多少帧（约 50 MB/1000 帧）
    loop_debug: bool = False         # 打印候选/拒绝原因
    use_imu_init: bool = True
    max_depth: float = 6.0
    map2d_res: float = 0.05
    map2d_stride: int = 2
    map2d_max_range: float = 4.0
    voxel: float = 0.03
    min_map_range: float = 0.18
    bounds: tuple[float, float, float, float] = (0.0, 0.0, 6.0, 5.0)
    init_pose: Pose | None = None      # 已知初始位姿（仿真用真值起点；实机给安装位姿）
    init_height: float = 0.32          # 没有 init_pose 时，用 IMU 重力对齐 + 这个高度起算


@dataclass
class StepResult:
    ts: float
    rstab: np.ndarray                  # 稳像后 RGB
    comp_deg: float                    # 本帧补偿掉的旋转角
    pose: Pose                         # 估计的世界位姿（用于建图）
    gt_pose: Pose | None
    icp: ICPResult
    n_occ_hits: int
    n_new_voxels: int
    flow_raw: float
    flow_stab: float
    timings: dict


class Pipeline:
    def __init__(self, cfg: PipelineConfig, intr_rgb: Intrinsics, intr_depth: Intrinsics,
                 truth_segments: np.ndarray | None = None):
        self.cfg = cfg
        self.intr_rgb = intr_rgb
        self.intr_depth = intr_depth
        self.attitude = AttitudeFilter()
        self.stabilizer = Stabilizer(intr_rgb, alpha_rot=cfg.alpha_rot, zoom=cfg.zoom)
        self.map2d = OccupancyGrid(bounds=cfg.bounds, res=cfg.map2d_res)
        self.map3d = VoxelMap(voxel=cfg.voxel)
        self.truth_segments = truth_segments

        self.pose = cfg.init_pose.copy() if cfg.init_pose is not None else Pose.identity()
        self._first = True
        self.prev_delta = Pose.identity()
        self.prev_cloud: tuple[np.ndarray, np.ndarray] | None = None
        self.prev_ts: float | None = None
        self.prev_rgb_gray: np.ndarray | None = None
        self.prev_stab_gray: np.ndarray | None = None
        self.flow_raw = M.FlowResidual()
        self.flow_stab = M.FlowResidual()
        self.timings = M.Timings()
        self.cmd_speed = float(cfg.cmd_speed or 0.0)
        self.prev_body_vel: np.ndarray | None = None
        # 回环相关（records: 每帧的世界点 + 颜色，用于回环后重建地图）
        self.records: list[tuple[Pose, np.ndarray, np.ndarray]] = []
        self.keyframes: list[dict] = []
        self.loops: list[dict] = []
        self.loop_applied = 0
        self._last_kf: dict | None = None
        self.height_obs = 0

        self.est_poses: list[Pose] = []
        self.gt_poses: list[Pose] = []
        self.R_imu: list[np.ndarray] = []
        self.R_ref: list[np.ndarray] = []
        self.comp_hist: list[float] = []
        self.ts_list: list[float] = []
        self.lost_frames = 0
        self.trace: list[tuple[float, float]] = []

    # ------------------------------------------------------------------ #
    def _cloud(self, frame: Frame):
        dm = frame.depth_m()
        pts, uv, valid = D.depth_to_cloud(dm, self.intr_depth, stride=self.cfg.cloud_stride)
        nrm, ok = D.cloud_normals(pts, self.intr_depth, stride=self.cfg.cloud_stride)
        pts_f, nrm_f = D.filter_cloud(pts, nrm, ok & valid,
                                      max_range=self.cfg.max_depth)
        if len(pts_f) > self.cfg.cloud_max_points:
            step = int(np.ceil(len(pts_f) / self.cfg.cloud_max_points))
            pts_f, nrm_f = pts_f[::step], nrm_f[::step]
        return pts_f.astype(np.float64), nrm_f.astype(np.float64), dm

    def _world_points_colored(self, frame: Frame, pose: Pose):
        dm = frame.depth_m()
        pts_c, uv, valid = D.depth_to_cloud(dm, self.intr_depth, stride=1)
        r = np.linalg.norm(pts_c, axis=1)
        keep = valid & (r > self.cfg.min_map_range) & (r < self.cfg.max_depth)
        pts_c, uv = pts_c[keep], uv[keep]
        pts_w = pose.transform(pts_c)

        rgb = frame.rgb
        h, w = rgb.shape[:2]
        sx = w / self.intr_depth.w
        sy = h / self.intr_depth.h
        u = np.clip((uv[:, 0] * sx).astype(np.int32), 0, w - 1)
        v = np.clip((uv[:, 1] * sy).astype(np.int32), 0, h - 1)
        return pts_w, rgb[v, u]

    # ------------------------------------------------------------------ #
    def step(self, frame: Frame, cmd_speed: float | None = None) -> StepResult:
        t_start = time.perf_counter()
        cfg = self.cfg
        if cmd_speed is not None:
            self.cmd_speed = float(cmd_speed)
        ts = frame.ts
        dt = (ts - self.prev_ts) if self.prev_ts is not None else (1.0 / 15.0)
        if frame.discontinuity:
            dt = 1.0 / 15.0          # 重连后板端时间戳可能从头开始，别拿它积分
        dt = float(np.clip(dt, 1e-3, 0.5))

        t0 = time.perf_counter()
        R_imu = self.attitude.update(frame.gyro, frame.accel, dt)
        timings = {"imu": (time.perf_counter() - t0) * 1e3}

        if self._first:
            # 实时模式没有真值：用 IMU 的重力对齐结果当世界姿态，
            # 高度取配置值。否则整套地图会带着相机的俯仰安装角一起歪。
            if cfg.init_pose is None:
                self.pose = Pose(R_imu.copy(), np.array([0.0, 0.0, cfg.init_height]))
            self._first = False
            self.R_imu0 = R_imu.copy()
            self.R_init = self.pose.R.copy()

        if cfg.rotation_source == "imu":
            # 姿态只信 IMU：ICP 再准也不让它改旋转。
            # 动机：点是面片时旋转在数学上不可观测（片状视场），ICP 会把偏航"转飞"
            # ——1400 帧全环实测出现过 87° 的翻转。陀螺短时是准的，把它锁死，
            # 只让 ICP 解平移，失败模式少一大类。
            self.pose.R = self.R_init @ (self.R_imu0.T @ R_imu)

        # --- 点云 + ICP ---
        t0 = time.perf_counter()
        pts, nrm, _ = self._cloud(frame)
        timings["cloud"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        if self.prev_cloud is None or frame.discontinuity:
            # 重连后的第一帧：时间戳和点云都不连续，别拿它算增量
            if frame.discontinuity:
                self.lost_frames += 1
            delta = Pose.identity()
            icp = ICPResult(Pose.identity(), 0, len(pts), 1.0, 0.0, True)
        else:
            gd = gyro_delta(frame.gyro, dt) if cfg.use_imu_init else Pose.identity()
            if cfg.prior_mode == "cv":
                prior_t = self.prev_delta
            elif cfg.prior_mode == "body":
                # 机体只有前进自由度：相机 z=前进、x=左右、y=上下。
                # 常规工况：先验只给很小的前进速度（常量），让几何说话。
                # 几何不足（点云少/量程被截断）时：改用**本帧底盘上报的速度**并加大权重——
                # 那时前进方向在点到面残差里不可观测，只有底盘速度能撑住。
                sparse = len(pts) < cfg.sparse_cloud_points
                if sparse and frame.body_vel is not None and cfg.use_body_vel:
                    v = np.asarray(frame.body_vel, dtype=np.float64)
                else:
                    v = np.array([0.0, 0.0, self.cmd_speed])
                prior_t = Pose(np.eye(3), v * dt)
                self._sparse = sparse
            else:
                prior_t = Pose.identity()
            # 热启动：旋转用陀螺（准），平移沿用上一帧增量（速度大体连续）
            init = Pose(gd.R, self.prev_delta.t.copy())
            # 几何不足（点太少/量程被截断）时，前进方向几乎不可观测，
            # 这时把权重挪给"底盘速度"这个先验——实测量程砍到 2.5 m 时
            # ATE 从 59 cm 压到 14 cm（见 out/robustness/）。
            wv = list(cfg.prior_weight_vec)
            if getattr(self, "_sparse", False):
                wv[2] = max(wv[2], cfg.sparse_forward_prior)
            icp = icp_point_to_plane(pts, nrm, self.prev_cloud[0], self.prev_cloud[1],
                                     init=init,
                                     prior=prior_t,
                                     prior_weight=cfg.prior_weight_t,
                                     prior_weight_vec=tuple(wv),
                                     prior_rot=gd,
                                     prior_weight_rot=(1e3 if cfg.rotation_source == "imu"
                                                       else cfg.prior_weight_r),
                                     max_iter=cfg.icp_max_iter,
                                     dist_start=cfg.icp_dist_start,
                                     dist_min=cfg.icp_dist_min)
            delta = icp.delta if icp.ok else gd
            if not icp.ok:
                self.lost_frames += 1
        timings["icp"] = (time.perf_counter() - t0) * 1e3

        self.prev_delta = delta
        if cfg.rotation_source == "imu":
            # 旋转已经由 IMU 给出，只把 ICP 的平移量搬到世界系
            self.pose = Pose(self.pose.R.copy(), self.pose.t + self.pose.R @ delta.t)
        else:
            self.pose = self.pose.compose(delta)

        # --- 高度修正：把地面平面钉在 z=0 ---
        if cfg.height_fix:
            z_plane = self._floor_plane_z(pts, nrm, self.pose)
            if z_plane is not None:
                self.pose.t[2] += cfg.height_fix_alpha * (-z_plane)
                self.height_obs += 1

        self.prev_cloud = (pts, nrm)

        # --- 稳像 ---
        t0 = time.perf_counter()
        rstab, comp = frame.rgb, 0.0
        if cfg.stabilize:
            rstab, _, comp = self.stabilizer.process(frame.rgb, R_imu, dt=dt)
        timings["stab"] = (time.perf_counter() - t0) * 1e3

        # --- 2D 栅格 ---
        t0 = time.perf_counter()
        hits = self.map2d.update(frame.depth_m(), self.intr_depth, self.pose,
                                 stride=cfg.map2d_stride, max_range=cfg.map2d_max_range)
        timings["map2d"] = (time.perf_counter() - t0) * 1e3

        # --- 3D 点云 ---
        t0 = time.perf_counter()
        ptw, col = self._world_points_colored(frame, self.pose)
        n_new = self.map3d.add(ptw, col)
        timings["map3d"] = (time.perf_counter() - t0) * 1e3

        # --- 回环：存帧 + 关键帧 + 候选匹配 ---
        t0 = time.perf_counter()
        if cfg.loop_closure and len(self.records) < cfg.max_records:
            # 存**相机系**点，位姿改了还能按新位姿重投影（存世界点就锁死了）
            pts_cam = ((ptw - self.pose.t) @ self.pose.R)[::3].astype(np.float32)
            self.records.append((pts_cam, np.asarray(col, dtype=np.uint8)[::3]))
            self._maybe_keyframe(pts, nrm)
        timings["loop"] = (time.perf_counter() - t0) * 1e3

        # --- 稳像残余（光流） ---
        t0 = time.perf_counter()
        g_raw = cv2.cvtColor(frame.rgb, cv2.COLOR_BGR2GRAY)
        g_stab = cv2.cvtColor(rstab, cv2.COLOR_BGR2GRAY)
        fr = fs = float("nan")
        if self.prev_rgb_gray is not None:
            fr = self.flow_raw.add(self.prev_rgb_gray, g_raw)
            if cfg.stabilize:
                fs = self.flow_stab.add(self.prev_stab_gray, g_stab)
        self.prev_rgb_gray, self.prev_stab_gray = g_raw, g_stab
        timings["flow"] = (time.perf_counter() - t0) * 1e3

        self.prev_ts = ts
        self.ts_list.append(ts)
        self.est_poses.append(self.pose)
        if frame.gt_pose is not None:
            self.gt_poses.append(frame.gt_pose)
        self.R_imu.append(R_imu)
        self.R_ref.append(self.stabilizer.R_ref if self.stabilizer.R_ref is not None else R_imu)
        self.comp_hist.append(comp)
        self.trace.append((float(self.pose.t[0]), float(self.pose.t[1])))
        timings["total"] = (time.perf_counter() - t_start) * 1e3
        for k, v in timings.items():
            self.timings.add(k, v)

        return StepResult(ts=ts, rstab=rstab, comp_deg=comp, pose=self.pose,
                          gt_pose=frame.gt_pose, icp=icp, n_occ_hits=hits,
                          n_new_voxels=n_new, flow_raw=fr, flow_stab=fs, timings=timings)

    def _floor_plane_z(self, pts: np.ndarray, nrm: np.ndarray, pose: Pose) -> float | None:
        """拟合地面平面，返回相机正下方的平面高度 z（米）。拟合不出返回 None。

        只用地板点（法向与重力方向平行、且朝上），两轮鲁棒最小二乘去掉边缘点。
        平面允许倾斜（坡道场景也能用）。
        """
        n_world = nrm @ pose.R.T
        m = n_world[:, 2] > 0.85
        if int(m.sum()) < 80:
            return None
        P = pts[m] @ pose.R.T + pose.t
        d_xy = np.linalg.norm(P[:, :2] - pose.t[:2], axis=1)
        P = P[d_xy < 3.5]
        if len(P) < 80:
            return None

        A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
        coef, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
        res = A @ coef - P[:, 2]
        keep = np.abs(res) < max(0.03, 3.0 * float(np.std(res)))
        if int(keep.sum()) >= 60:
            coef, *_ = np.linalg.lstsq(A[keep], P[keep, 2], rcond=None)
        return float(coef[0] * pose.t[0] + coef[1] * pose.t[1] + coef[2])

    # ------------------------------------------------------------------ #
    # 回环
    # ------------------------------------------------------------------ #
    def _path_len(self, i: int, j: int) -> float:
        t = np.array([p.t for p in self.est_poses[i:j + 1]])
        if len(t) < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(t, axis=0), axis=1).sum())

    def _maybe_keyframe(self, pts: np.ndarray, nrm: np.ndarray) -> None:
        cfg = self.cfg
        # 注意：此刻 self.pose 还没被 append 到 est_poses，它的下标是 len(est_poses)
        idx = len(self.est_poses)
        if self._last_kf is not None:
            if float(np.linalg.norm(self.pose.t - self._last_kf["pose"].t)) < cfg.keyframe_dist:
                return
        kf = {"idx": idx, "pose": self.pose.copy(), "pts": pts.copy(), "nrm": nrm.copy()}
        # 关键帧必须够"实"：朝走廊尽头看时有效点可能只有三四百个，
        # 拿它当回环目标会让 ICP 连 30 个对应都凑不出来（实测 inl=0.00）。
        if len(pts) < 800:
            if cfg.loop_debug:
                print(f"  [kf {idx}] 点太少 ({len(pts)})，不入关键帧")
            return
        # 候选：位置接近 + 索引隔得够远 + **走过的路远大于直线距离**
        # 最后这条是关键：不加的话"上一个关键帧"也满足"位置接近"，会被当成回环，
        # 实测会检出 17 条假回环，把地图越"修"越糊（占据格 529 → 1051）。
        for old in self.keyframes:
            if idx - old["idx"] < cfg.loop_min_gap:
                continue
            euclid = float(np.linalg.norm(kf["pose"].t - old["pose"].t))
            if euclid > cfg.loop_radius:
                continue
            plen = self._path_len(old["idx"], idx)
            if plen < max(3.0, 3.0 * euclid):
                if cfg.loop_debug:
                    print(f"  [kf {idx}] 候选 {old['idx']} 被路径长度拒绝 "
                          f"(euclid {euclid:.2f} m, path {plen:.2f} m)")
                continue
            rel_odom = old["pose"].inverse().compose(kf["pose"])
            # ① 先做 2D 互相关粗配准（把 0.7 m 级的平移误差压到几厘米）
            cur_w = kf["pose"].transform(kf["pts"])
            old_w = old["pose"].transform(old["pts"])
            cmask = (cur_w[:, 2] > -0.05) & (cur_w[:, 2] < 2.0)
            omask = (old_w[:, 2] > -0.05) & (old_w[:, 2] < 2.0)
            dx, dy, q = correlative_shift(cur_w[cmask, :2], old_w[omask, :2])
            if cfg.loop_debug:
                print(f"    → 互相关 (dx,dy)=({dx:.3f},{dy:.3f}) q={q:.2f}")
            if q < 1e-3:
                dx = dy = 0.0
            kf_guess = Pose(kf["pose"].R, kf["pose"].t + np.array([dx, dy, 0.0]))
            rel_odom = old["pose"].inverse().compose(kf_guess)

            # ② ICP 精修（此时初值已经足够近，阈值可以收紧）
            res = icp_point_to_plane(kf["pts"], kf["nrm"], old["pts"], old["nrm"],
                                     init=rel_odom, prior=rel_odom, prior_weight=0.05,
                                     prior_rot=rel_odom, prior_weight_rot=3.0,
                                     max_iter=30, dist_start=0.3, dist_min=0.05)
            if cfg.loop_debug:
                print(f"  [kf {idx}] 候选 {old['idx']} euclid {euclid:.2f} m "
                      f"n={len(kf['pts'])}/{len(old['pts'])} "
                      f"|rel_t|={np.linalg.norm(rel_odom.t)*1000:.0f}mm: "
                      f"ok={res.ok} it={res.iterations} inl={res.ratio:.2f} "
                      f"rmse={res.rmse*1000:.1f}mm "
                      f"|dt|={np.linalg.norm(res.delta.t - rel_odom.t)*1000:.0f}mm")
            if not res.ok:
                continue
            err = float(np.linalg.norm(res.delta.t - rel_odom.t))
            if err > cfg.loop_max_correction:
                continue
            self.loops.append({"i": old["idx"], "j": idx, "T": res.delta,
                               "residual_m": err, "inlier": res.ratio})
            break
        self.keyframes.append(kf)
        self._last_kf = kf

    def close_loops(self) -> int:
        """用**线性最小二乘位姿图**把回环约束摊开（只解平移，旋转信 IMU）。

        为什么不逐个 ramp：两圈 24 条约束时，顺序 ramp 会把同一个节点反复拉扯，
        实测 ATE 从 4.6 cm 劣化到 127 cm、2D 误检 84%。

        为什么可以只解平移：旋转由 IMU 锁死（误差 0.0–2.6°），
        把 R_i 当常量后，每条边都是一次线性约束 t_j - t_i = d，
        整张图就是稀疏线性最小二乘，`lsqr` 一次解完。
        """
        if not self.loops:
            return 0
        import scipy.sparse as sp
        from scipy.sparse.linalg import lsqr

        N = len(self.est_poses)
        if N < 3:
            return 0
        w_odom, w_loop, w_anchor = 1.0, 4.0, 1e3

        rows, cols, vals, rhs = [], [], [], []
        r = 0
        # 里程计边：相邻帧的位移（用当前估计的世界系位移当观测）
        for k in range(N - 1):
            d = self.est_poses[k + 1].t - self.est_poses[k].t
            for c in range(3):
                rows += [r, r]
                cols += [k * 3 + c, (k + 1) * 3 + c]
                vals += [-w_odom, w_odom]
                rhs.append(w_odom * float(d[c]))
                r += 1
        # 回环边：目标位姿 = 关键帧位姿 ∘ 匹配结果
        n_used = 0
        for lp in self.loops:
            i, j, T = lp["i"], lp["j"], lp["T"]
            if not (0 <= i < j < N):
                continue
            d = self.est_poses[i].R @ T.t
            if float(np.linalg.norm(d)) > self.cfg.loop_max_correction:
                continue
            for c in range(3):
                rows += [r, r]
                cols += [i * 3 + c, j * 3 + c]
                vals += [-w_loop, w_loop]
                rhs.append(w_loop * float(d[c]))
                r += 1
            n_used += 1
        if n_used == 0:
            return 0
        # 锚住第一帧，消掉整体漂移自由度
        t0 = self.est_poses[0].t
        for c in range(3):
            rows.append(r)
            cols.append(c)
            vals.append(w_anchor)
            rhs.append(w_anchor * float(t0[c]))
            r += 1

        A = sp.csr_matrix((vals, (rows, cols)), shape=(r, N * 3))
        sol = lsqr(A, np.asarray(rhs, dtype=np.float64), atol=1e-10, btol=1e-10,
                   iter_lim=4000)[0]
        if not np.all(np.isfinite(sol)):
            return 0
        new_t = sol.reshape(N, 3)
        old_t = np.array([p.t for p in self.est_poses])
        move = np.linalg.norm(new_t - old_t, axis=1)
        move_rms = float(np.sqrt(np.mean(move ** 2)))
        if self.cfg.loop_debug:
            print(f"  [loop] 优化后位移 RMS {move_rms*100:.1f} cm "
                  f"(门限 {self.cfg.loop_min_correction*100:.0f} cm)")
        # 修正量小于回环测量本身的噪声时**不动地图**：
        # 40 m 两圈实测，回环把 4.6 cm 改到 8.1 cm、2D 误检从 8% 涨到 52%，
        # 因为约束自身的误差已经大于它要修的东西。真出现米级漂移时这个门限才有意义。
        if move_rms < self.cfg.loop_min_correction:
            self.loop_applied = 0
            return 0
        for k in range(N):
            self.est_poses[k] = Pose(self.est_poses[k].R.copy(), new_t[k].copy())
        self.pose = self.est_poses[-1]
        self.loop_applied = n_used
        return n_used

    def rebuild_maps(self) -> None:
        """按修正后的位姿重建 2D/3D 地图（只重建，不重新估计）。"""
        self.map2d = OccupancyGrid(bounds=self.cfg.bounds, res=self.cfg.map2d_res)
        self.map3d = VoxelMap(voxel=self.cfg.voxel)
        self.trace = []
        for k, (pts_cam, col) in enumerate(self.records):
            if k >= len(self.est_poses):
                break
            pose = self.est_poses[k]
            pw = pts_cam @ pose.R.T + pose.t
            self.map2d.add_points(pw, pose.t[0], pose.t[1])
            self.map3d.add(pw, col)
            self.trace.append((float(pose.t[0]), float(pose.t[1])))

    # ------------------------------------------------------------------ #
    def metrics(self) -> dict:
        out: dict = {
            "n_frames": len(self.est_poses),
            "lost_frames": self.lost_frames,
            "map3d": self.map3d.stats(),
            "timings_ms": self.timings.summary(),
        }
        if self.gt_poses and len(self.gt_poses) == len(self.est_poses):
            aligned = self.cfg.init_pose is None
            out["ate"] = M.ate(self.est_poses, self.gt_poses, align=aligned)
            out["rot_err"] = M.rotation_error_deg(self.est_poses, self.gt_poses)
        if len(self.R_imu) > 2:
            dts = np.diff(np.asarray(self.ts_list, dtype=np.float64))
            dts[dts <= 1e-6] = 1.0 / 15.0
            dts = np.clip(dts, 1e-3, 2.0)
            out["jitter"] = {
                "raw_deg_s": M.rms_angular_speed(self.R_imu, dts),
                "stab_deg_s": M.rms_angular_speed(self.R_ref, dts),
                "comp_mean_deg": float(np.mean(self.comp_hist)) if self.comp_hist else 0.0,
                "comp_p95_deg": float(np.percentile(self.comp_hist, 95)) if self.comp_hist else 0.0,
            }
        out["flow"] = {"raw": self.flow_raw.summary(), "stab": self.flow_stab.summary()}
        out["map2d"] = self.map2d.evaluate(self.truth_segments) if self.truth_segments is not None else {}
        return out

    def finish(self, out_dir: str) -> dict:
        os.makedirs(out_dir, exist_ok=True)
        if self.cfg.loop_closure:
            n_applied = self.close_loops()
            if n_applied:
                self.rebuild_maps()
            print(f"[loop] 候选 {len(self.loops)} 条，应用 {n_applied} 条，"
                  f"关键帧 {len(self.keyframes)}")
        self.map2d.to_pgm(os.path.join(out_dir, "map2d.pgm"), np.array(self.trace))
        self.map2d.to_rgb(os.path.join(out_dir, "map2d.png"), np.array(self.trace),
                          self.truth_segments)
        self.map3d.export_ply(os.path.join(out_dir, "cloud.ply"))
        m = self.metrics()
        with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
        return m
