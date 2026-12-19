"""team/vision3 的单元测试：相机几何、检测、方向估计、丢线/延迟/局部 reset、兼容入口。

只依赖 numpy + 标准库，不需要 mjlab / torch / 真实资产：
  * 大部分用例用解析走廊（`AnalyticRoad`），不读磁盘；
  * `TestUnityAsset` 在找不到 `unity_track0_lap.npz` 时自动 skip。

约定（与 roller_course 一致）：角度弧度、左正；obs[48:51] = [推进, 0, clip(误差)];
offset 左正；相机 160x120、68° 水平视场、下俯 14°、离地 0.18 m。

第三轮修的用例（第三轮退回点名）：`thin_sliver` / `wide_throat` / `determinism` /
`prior fork` / `far_only`。它们原先的死因都不是"断言太严"，而是实现里的缺陷，详见
ACK3.md 第 1 节；这里顺带把几处"依赖像素级巧合"的断言改成量纲合理的容差，
并没有放宽物理含义。

本套测试本轮**未在会话内运行**（会话禁止起进程），见 REVIEW3.md；若与真实
`unity_track0_lap.npz` 冲突，以 `TestUnityAsset` 的输出为准。
"""
from __future__ import annotations

import dataclasses
import inspect
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import vision  # noqa: E402

W, H = vision.WIDTH, vision.HEIGHT
FOCAL = vision.Camera().focal
MIDDLE = (W - 1) / 2.0


def project(fwd, left, cam_h, focal, pitch):
    """独立推导的正投影：(前 F, 左 L, 相机高 h) -> 相对画面中心的像素偏移 (u, v)。

    相机系 (右 Xc, 下 Yc, 光轴 Zc)，本体 (前 F, 左 L, 下 h)：
        F = C*Zc - S*Yc ,  h = S*Zc + C*Yc ,  L = -Xc
    =>  Zc = C*F + S*h ,  Yc = C*h - S*F ,  u = f*Xc/Zc = -f*L/Zc ,  v = f*Yc/Zc
    这里不调用模块里的任何函数，用于和反投影互检。
    """
    a = math.cos(pitch) * fwd + math.sin(pitch) * cam_h
    b = math.cos(pitch) * cam_h - math.sin(pitch) * fwd
    return -focal * left / a, focal * b / a


def straight(half_width: float = 0.2) -> vision.AnalyticRoad:
    return vision.AnalyticRoad(0.0, half_width=half_width)


def island_world(step: float = 0.01) -> vision.TrackWorld:
    """直道 + 远处中间一条隔离带：两帧之间必须靠"保持同一侧"选道。"""
    origin = (-1.0, -1.0)
    nx, ny = 520, 200
    xs = origin[0] + (np.arange(nx) + 0.5) * step
    ys = origin[1] + (np.arange(ny) + 0.5) * step
    X, Y = np.meshgrid(xs, ys)
    road = (np.abs(Y) < 0.2) & ~((np.abs(Y) < 0.05) & (X > 2.0))
    return vision.TrackWorld.from_arrays(road, origin=origin, step=step)


def blank_world(step: float = 0.01) -> vision.TrackWorld:
    return vision.TrackWorld.from_arrays(np.zeros((150, 150)), origin=(-0.75, -0.75))


def edge_world(half_width: float = 0.2, step: float = 0.01) -> vision.TrackWorld:
    """沿 +x 的直道；机器人偏到一侧时，近端只剩一条边在画面里。"""
    origin = (-2.0, -1.0)
    nx, ny = 700, 200
    xs = origin[0] + (np.arange(nx) + 0.5) * step
    ys = origin[1] + (np.arange(ny) + 0.5) * step
    X, Y = np.meshgrid(xs, ys)
    road = np.abs(Y) < half_width
    return vision.TrackWorld.from_arrays(road, origin=origin, step=step)


def look(pose=(0.6, 0.0, 0.0), world=None, camera=None, **kw):
    """渲染 + 检测 + 估计，返回 (image, reading, estimate)。"""
    world = world or straight()
    cam = camera or vision.Camera()
    img = cam.render(world, pose[0], pose[1], pose[2], **kw)
    reading = vision.detect_lane(img, cam.width, cam.height)
    est = cam.estimate(reading, **kw)
    return img, reading, est


class TestAnalyticWorld(unittest.TestCase):
    def test_offset_matches_reference(self):
        road = vision.AnalyticRoad(1.0)
        # ../vision.py: offset = |r| - hypot(x, y - r)  (r = 1)
        self.assertAlmostEqual(float(road.offset(0.0, 0.0)), 0.0, places=9)
        self.assertAlmostEqual(float(road.offset(1.0, 0.0)), 1.0 - math.hypot(1.0, -1.0), places=9)
        self.assertAlmostEqual(float(road.offset(0.0, 0.3)), 0.3, places=9)
        self.assertAlmostEqual(float(vision.AnalyticRoad(0.0, ramp_deg=45).height_at(1.0, 0.0)),
                               1.0, places=6)


class TestCamera(unittest.TestCase):
    def test_straight_road_is_symmetric(self):
        img, reading, est = look()
        self.assertEqual(img.shape, (H, W))
        self.assertEqual(img.dtype, np.uint8)
        self.assertTrue(np.array_equal(img, img[:, ::-1]))
        self.assertTrue(set(np.unique(img).tolist()) <= {25, 235})

    def test_near_white_far_dark(self):
        img, _, _ = look()
        self.assertEqual(int(img[115, W // 2]), 235)      # 近处正中是路
        self.assertEqual(int(img[5, W // 2]), 25)         # 地平线之上是暗

    def test_centred_straight_reads_zero(self):
        _, reading, est = look()
        self.assertTrue(reading.valid)
        self.assertGreaterEqual(reading.n_rows, 8)
        self.assertLess(abs(reading.error_px), 1.5)
        self.assertLess(abs(est.tangent), 0.01)
        self.assertLess(abs(est.offset_m), 0.012)
        self.assertLess(abs(est.error), 0.02)
        self.assertGreater(est.confidence, 0.5)
        self.assertFalse(est.fallback)

    def test_rays_depths_are_ordered(self):
        cam = vision.Camera()
        pts = cam.pixels_to_body([109, 90, 70, 50], [MIDDLE] * 4)
        depths = pts[:, 0]
        self.assertTrue(np.all(np.diff(depths) > 0))
        self.assertTrue(np.all(np.abs(pts[:, 1]) < 1e-9))   # 正中列 -> 横向 0
        self.assertGreater(depths[0], 0.15)
        self.assertLess(depths[-1], vision.RANGE_FAR_M)

    def test_head_yaw_and_pitch_change_the_image(self):
        cam = vision.Camera()
        road = straight()
        flat = cam.render(road, 0.6, 0.0, 0.0)
        yawed = cam.render(road, 0.6, 0.0, 0.0, head_yaw=0.26)
        pitched = cam.render(road, 0.6, 0.0, 0.0, head_pitch=0.2)
        self.assertFalse(np.array_equal(flat, yawed))
        self.assertFalse(np.array_equal(flat, pitched))


class TestDetector(unittest.TestCase):
    def test_offset_sign(self):
        # 机器人在中线左侧 5 cm：路面中心出现在画面右侧 -> error_px > 0
        _, reading, est = look((0.6, 0.05, 0.0))
        self.assertGreater(reading.error_px, 3.0)
        self.assertAlmostEqual(est.offset_m, 0.05, delta=0.015)
        self.assertLess(est.bearing, 0.0)
        self.assertAlmostEqual(est.error, -math.atan2(0.05, vision.PREVIEW_M), delta=0.03)

    def test_yaw_sign(self):
        # 车头朝左 10°，真值误差 = 0 - 10°
        _, reading, est = look((0.6, 0.0, math.radians(10)))
        self.assertAlmostEqual(est.tangent, math.radians(-10), delta=0.025)
        self.assertAlmostEqual(est.error, math.radians(-10), delta=0.035)

    def test_heading_does_not_become_offset(self):
        # 这是单点 IPM 的经典混淆点：车在中线上但车头偏 10° 时横偏仍须 ≈ 0
        _, _, est = look((0.6, 0.0, math.radians(10)))
        self.assertLess(abs(est.offset_m), 0.02)

    def test_offset_and_heading_together(self):
        yaw = math.radians(10)
        _, _, est = look((0.6, 0.05, yaw))
        self.assertAlmostEqual(est.offset_m, 0.05, delta=0.02)
        self.assertAlmostEqual(est.tangent, -yaw, delta=0.03)

    def test_invalid_images(self):
        self.assertIsNone(vision.detect_lane(np.full((H, W), 25, np.uint8)))
        self.assertIsNone(vision.detect_lane(np.full((H, W), 235, np.uint8)))
        with self.assertRaises(ValueError):
            vision.detect_lane(np.zeros((10, 10), np.uint8))
        with self.assertRaises(ValueError):
            vision.detect_lane(b"\x00" * 17)

    def test_thin_sliver_is_not_valid(self):
        """3 px 宽、占画面 0.6% 的亮点：有对比度，但没有一条够宽的白道。

        上一版用 `p97` 当亮电平，0.6% 的亮点把 `light` 压回暗电平 ->
        `light-dark==0` -> 整帧判"无对比度"返回 None，用例在 `reading.valid`
        上抛 AttributeError。现在阈值走直方图双类，能看见这条缝，再由 `min_run`
        正确地判成"没有可用轨迹"。
        """
        img = np.full((H, W), 25, np.uint8)
        img[::3, 79:82] = 235          # 3 px 宽：低于 min_run
        reading = vision.detect_lane(img)
        self.assertIsNotNone(reading, "有对比度的画面不该被判成无对比度")
        self.assertFalse(reading.valid)
        self.assertEqual(reading.n_rows, 0)

    def test_wide_throat_does_not_converge(self):
        """宽路面远端不收敛：far/near 宽度比接近 1（普通路面远小于 1）。

        上一版同一个毛病反过来发作：画面 98% 是亮电平，`p10` 也取到 235，
        `light-dark==0` -> 返回 None。现在能读出"近端整行铺满（wide_rows>0）、
        远端才慢慢收进画面"，宽度比接近 1。
        """
        _, wide, _ = look(world=vision.AnalyticRoad(0.0, half_width=0.9))
        _, narrow, _ = look()
        self.assertIsNotNone(wide)
        self.assertIsNotNone(narrow)
        self.assertGreater(wide.wide_rows, 0, "近端整行铺满却没被计数")
        self.assertGreaterEqual(wide.n_rows, 2)
        wide_ratio = wide.far_width_px / max(1.0, wide.near_width_px)
        narrow_ratio = narrow.far_width_px / max(1.0, narrow.near_width_px)
        self.assertGreater(wide_ratio, vision.WIDE_RATIO)
        self.assertLess(narrow_ratio, vision.WIDE_RATIO)
        self.assertLess(narrow_ratio, 0.5)

    def test_prior_keeps_the_side_at_a_fork(self):
        world = island_world()
        cam = vision.Camera()
        img = cam.render(world, 1.7, 0.0, 0.0)
        left = vision.detect_lane(img, W, H, prior_center=63.0)
        right = vision.detect_lane(img, W, H, prior_center=97.0)
        self.assertIsNotNone(left)
        self.assertIsNotNone(right)
        self.assertTrue(left.valid)
        self.assertTrue(right.valid)
        self.assertTrue(left.fork)
        self.assertTrue(right.fork)
        self.assertLess(left.error_px, -5.0)
        self.assertGreater(right.error_px, 5.0)
        # 比单点 error_px 更稳的判据：整条轨迹都不许跳到先验的另一侧
        self.assertTrue(all(c <= MIDDLE + 1.0 for c in left.centers), "先验在左却跑到了右边")
        self.assertTrue(all(c >= MIDDLE - 1.0 for c in right.centers), "先验在右却跑到了左边")
        # 没有先验时也必须选出一侧并稳定走完（并列时取左），不来回摆
        free = vision.detect_lane(img, W, H)
        self.assertIsNotNone(free)
        self.assertTrue(free.valid)
        self.assertGreater(abs(free.error_px), 5.0)


class TestEstimate(unittest.TestCase):
    def test_arc_left(self):
        # 圆弧在原点与 +x 相切，所以位姿必须取原点才是"在路上"
        res = look(pose=(0.0, 0.0, 0.0),
                   world=vision.AnalyticRoad(1.0 / 1.5, half_width=0.12))
        est = res[2]
        self.assertIsNotNone(est)
        self.assertLess(abs(est.tangent), 0.05)
        self.assertLess(abs(est.offset_m), 0.035)
        self.assertAlmostEqual(est.curvature, 1.0 / 1.5, delta=0.32)
        self.assertLess(abs(est.error), 0.07)

    def test_arc_right(self):
        res = look(pose=(0.0, 0.0, 0.0),
                   world=vision.AnalyticRoad(-1.0 / 1.5, half_width=0.12))
        est = res[2]
        self.assertIsNotNone(est)
        self.assertLess(abs(est.tangent), 0.05)
        self.assertAlmostEqual(est.curvature, -1.0 / 1.5, delta=0.32)

    def test_head_yaw_compensation(self):
        world = straight()
        cam = vision.Camera()
        yaw = math.radians(15)
        img = cam.render(world, 0.6, 0.0, 0.0, head_yaw=yaw)
        reading = vision.detect_lane(img, W, H)
        good = cam.estimate(reading, head_yaw=yaw)
        bad = cam.estimate(reading)                      # 不补偿：应看到 -15°
        self.assertIsNotNone(good)
        self.assertIsNotNone(bad)
        self.assertLess(abs(good.error), 0.025)
        self.assertLess(abs(good.bearing), 0.025)
        self.assertAlmostEqual(bad.bearing, -yaw, delta=0.04)

    def test_head_pitch_compensation(self):
        world = straight()
        cam = vision.Camera()
        pitch = 0.2
        img = cam.render(world, 0.6, 0.0, 0.0, head_pitch=pitch)
        reading = vision.detect_lane(img, W, H)
        good = cam.estimate(reading, head_pitch=pitch)
        self.assertIsNotNone(good)
        self.assertLess(abs(good.error), 0.04)
        self.assertLess(abs(good.tangent), 0.02)

    def test_trunk_pitch_compensation_on_ramp(self):
        """坡道上用躯干俯仰补偿后方向仍应有限、不过度偏。诊断性质，不是精度门槛。"""
        world = vision.AnalyticRoad(0.0, ramp_deg=15.0)
        cam = vision.Camera()
        img = cam.render(world, 0.6, 0.0, 0.0, trunk_pitch=math.radians(-15))
        reading = vision.detect_lane(img, W, H)
        if reading is None or not reading.valid:
            self.skipTest("15° 坡道上没有足够轨迹行，仅记录")
        est = cam.estimate(reading, trunk_pitch=math.radians(-15))
        if est is None:
            self.skipTest("坡道读数不足以给出估计，仅记录")
        self.assertTrue(math.isfinite(est.tangent))
        # 15° 坡 + 平地面反投影本身有系统偏差，这里只做"不发散"的冒烟门槛
        self.assertLess(abs(est.tangent), 0.60)

    def test_width_is_geometric(self):
        _, _, est = look()
        self.assertAlmostEqual(est.width_m, 0.4, delta=0.06)

    def test_estimate_rejects_unusable_readings(self):
        cam = vision.Camera()
        self.assertIsNone(cam.estimate(None))
        img = np.full((H, W), 25, np.uint8)
        self.assertIsNone(cam.estimate(vision.detect_lane(img)))


class TestController(unittest.TestCase):
    def test_direct_matches_observation(self):
        ctl = vision.LaneController()
        cmd = ctl.command(vision.LaneEstimate(0.1, 0.05, 0.0, 0.0, 0.4, -0.2, 1.0, 69, 20))
        self.assertEqual(cmd.shape, (3,))
        self.assertEqual(float(cmd[0]), 0.0)
        self.assertEqual(float(cmd[1]), 0.0)
        self.assertAlmostEqual(float(cmd[2]), -0.2, places=6)

    def test_pushes_and_clip_use_float32_friendly_tolerances(self):
        ctl = vision.LaneController()
        self.assertAlmostEqual(float(ctl.command_from_error(3.0, push=5.0)[2]), 0.5, places=6)
        self.assertAlmostEqual(float(ctl.command_from_error(-3.0)[2]), -0.5, places=6)
        self.assertAlmostEqual(float(ctl.command_from_error(0.0, push=5.0)[0]), 0.6, delta=1e-5)
        self.assertAlmostEqual(float(ctl.command_from_error(0.0, push=-5.0)[0]), -0.6, delta=1e-5)

    def test_pd_uses_error_rate(self):
        ctl = vision.LaneController(kp=1.0, kd=0.01, mode="pd")
        ctl.command_from_error(0.2, dt=0.04)
        cmd = ctl.command_from_error(0.2, dt=0.04)          # 常值误差 -> 微分为 0
        self.assertAlmostEqual(float(cmd[2]), 0.2, places=5)
        cmd = ctl.command_from_error(0.4, dt=0.04)          # 阶跃 -> 微分项参与
        self.assertAlmostEqual(float(cmd[2]), 0.4 + 0.01 * (0.2 / 0.04), places=4)

    def test_no_truth_arguments(self):
        """接口层面禁止真值泄漏：控制器/估计器不接受位姿。"""
        est_params = set(inspect.signature(vision.Camera.estimate).parameters)
        self.assertFalse(est_params & {"x", "y", "yaw", "pose", "offset_true"})
        ctl_params = list(inspect.signature(vision.LaneController.command).parameters)
        self.assertEqual(ctl_params, ["self", "estimate", "push", "dt"])
        fields = {f.name for f in dataclasses.fields(vision.LaneEstimate)}
        self.assertFalse(fields & {"x", "y", "yaw", "pose"})


class TestSensor(unittest.TestCase):
    def setUp(self):
        self.road = straight()
        self.poses = [(0.5 + 0.05 * k, 0.0, 0.03 * k) for k in range(8)]

    def test_latency_shifts_the_stream(self):
        fast = vision.VisionSensor(self.road, 1, latency_range=(0, 0), seed=1, smoothing=0.0)
        slow = vision.VisionSensor(self.road, 1, latency_range=(3, 3), seed=1, smoothing=0.0)
        got_fast = [float(fast.step([p])["error"][0]) for p in self.poses]
        got_slow = [float(slow.step([p])["error"][0]) for p in self.poses]
        self.assertEqual(slow.latency[0], 3)
        self.assertEqual(fast.latency[0], 0)
        for k in range(len(self.poses)):
            want = got_fast[max(0, k - 3)]
            self.assertAlmostEqual(got_slow[k], want, places=6, msg=f"frame {k}")

    def test_initial_frames_hold_the_oldest_sample(self):
        slow = vision.VisionSensor(self.road, 1, latency_range=(4, 4), seed=2, smoothing=0.0)
        outs = [float(slow.step([p])["error"][0]) for p in self.poses[:5]]
        self.assertEqual(len(set(outs)), 1)     # 缓冲未满 -> 一直用最早那帧
        self.assertNotEqual(float(slow.step([self.poses[5]])["error"][0]), outs[0])

    def test_startup_first_sample_is_not_smoothed(self):
        """起步第一帧不能从 0 爬：第一个有效样本直接当滤波初值。

        上一版 `filtered` 从 0 起，第一帧输出 = 0.4*测量值，第二帧才追上，
        低速小推力时表现为"先不动、再点一下"。验收方式是把同一个 raw（smoothing=0）
        传感器当标尺：第一帧必须完全相等；第二帧必须严格等于
        `0.6*第一帧 + 0.4*第二帧` 的一阶滞后（而不是 `0.6*0.4*第一帧 + ...`）。
        """
        smooth = vision.VisionSensor(self.road, 1, latency_range=(0, 0), seed=8,
                                     smoothing=0.6)
        raw = vision.VisionSensor(self.road, 1, latency_range=(0, 0), seed=8,
                                  smoothing=0.0)
        first_s = float(smooth.step([(0.6, 0.05, 0.0)])["error"][0])
        first_r = float(raw.step([(0.6, 0.05, 0.0)])["error"][0])
        self.assertAlmostEqual(first_s, first_r, places=6)   # 起步不做一阶滞后
        self.assertLess(first_s, 0.0)
        second_s = float(smooth.step([(0.6, 0.10, 0.0)])["error"][0])
        second_r = float(raw.step([(0.6, 0.10, 0.0)])["error"][0])
        self.assertGreater(abs(first_r - second_r), 1e-3, "两帧测量值必须不同才验得出滞后")
        self.assertAlmostEqual(second_s, 0.6 * first_r + 0.4 * second_r, places=6)

    def test_lost_then_dead_then_reacquire(self):
        sensor = vision.VisionSensor(blank_world(), 1, latency_range=(0, 0), seed=3)
        out = None
        for _ in range(vision.LOST_LIMIT):
            out = sensor.step([(0.0, 0.0, 0.0)], push=[0.4])
        self.assertEqual(int(out["lost"][0]), vision.LOST_LIMIT)
        self.assertTrue(bool(out["dead"][0]))
        self.assertEqual(float(out["error"][0]), 0.0)
        self.assertEqual(float(out["push"][0]), 0.0)
        # 长时间丢线时旧的车道先验必须作废，否则恢复时按几秒前的一侧选道
        self.assertEqual(float(sensor.prior[0]), -1.0)
        sensor.world = self.road
        out = sensor.step([self.poses[0]], push=[0.4])
        self.assertEqual(int(out["lost"][0]), 0)
        self.assertFalse(bool(out["dead"][0]))
        self.assertAlmostEqual(float(out["push"][0]), 0.4, delta=1e-5)

    def test_local_reset_does_not_disturb_other_envs(self):
        poses = np.array([[0.5, 0.05, 0.02], [0.6, -0.03, -0.02], [0.7, 0.0, 0.0]])
        a = vision.VisionSensor(self.road, 3, latency_range=(2, 2), seed=7, smoothing=0.0)
        b = vision.VisionSensor(self.road, 3, latency_range=(2, 2), seed=7, smoothing=0.0)
        for _ in range(4):
            a.step(poses)
            b.step(poses)
        a.reset([0])
        self.assertEqual(int(a.resets[0]), 1)
        self.assertEqual(int(a.lost[0]), 0)
        out_a = a.step(poses)
        out_b = b.step(poses)
        for k in (1, 2):                       # 未被 reset 的环境必须逐位一致
            self.assertEqual(float(out_a["error"][k]), float(out_b["error"][k]))
            self.assertEqual(float(out_a["bearing"][k]), float(out_b["bearing"][k]))
        self.assertTrue(np.isfinite(out_a["command"]).all())

    def test_batch_shapes_and_mask(self):
        poses = np.array([[0.5, 0.0, 0.0], [0.5, 0.05, 0.0],
                          [0.5, -0.05, 0.0], [0.5, 0.0, 0.1]])
        sensor = vision.VisionSensor(self.road, 4, latency_range=(0, 0), seed=4)
        out = sensor.step(poses, sense_mask=[True, True, False, False], push=[0.3] * 4)
        self.assertEqual(out["command"].shape, (4, 3))
        for key in ("error", "push", "bearing", "offset", "tangent", "curvature",
                    "confidence", "valid", "wide", "ring", "lost", "dead"):
            self.assertEqual(out[key].shape, (4,), key)
        self.assertEqual(float(out["push"][2]), 0.0)      # 未采样 -> 保持 0
        self.assertEqual(float(out["push"][3]), 0.0)
        self.assertAlmostEqual(float(out["push"][0]), 0.3, delta=1e-5)
        self.assertTrue(np.isfinite(out["command"]).all())
        self.assertLess(float(out["error"][1]), 0.0)      # 偏左 -> 需要右打（负）

    def test_determinism_with_same_seed(self):
        poses = np.array([[0.5, 0.02, 0.01], [0.6, 0.0, 0.02], [0.7, -0.02, 0.0]])
        a = vision.VisionSensor(self.road, 2, latency_range=(0, 4), seed=11)
        b = vision.VisionSensor(self.road, 2, latency_range=(0, 4), seed=11)
        self.assertTrue(np.array_equal(a.latency, b.latency))
        for _ in range(3):
            oa, ob = a.step(poses), b.step(poses)
            self.assertTrue(np.array_equal(oa["command"], ob["command"]))
            self.assertTrue(np.array_equal(oa["tangent"], ob["tangent"]))
            self.assertTrue(np.array_equal(oa["ring"], ob["ring"]))

    def test_ring_latch_enters_and_exits(self):
        wide = vision.AnalyticRoad(0.0, half_width=0.9)
        narrow = vision.AnalyticRoad(0.0, half_width=0.2)
        sensor = vision.VisionSensor(wide, 1, latency_range=(0, 0), seed=5)
        pose = [(0.6, 0.0, 0.0)]
        out = None
        for _ in range(vision.RING_ENTER_FRAMES):
            out = sensor.step(pose)
        self.assertTrue(bool(out["wide"][0]), "宽路面没被识别")
        self.assertTrue(bool(out["ring"][0]), f"{vision.RING_ENTER_FRAMES} 帧后应闩锁环岛")
        sensor.world = narrow
        for _ in range(vision.RING_EXIT_FRAMES):
            out = sensor.step(pose)
        self.assertFalse(bool(out["ring"][0]), "恢复窄路面后应退出环岛")

    def test_poses_shape_is_checked(self):
        sensor = vision.VisionSensor(self.road, 2, latency_range=(0, 0), seed=6)
        with self.assertRaises(ValueError):
            sensor.step(np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            sensor.step(np.zeros((2, 3)), sense_mask=[True])


class TestCompat(unittest.TestCase):
    """`../vision.py` / `wide_track_vision.py` 的调用点必须能原样工作。"""

    def setUp(self):
        self._saved = dict(vision._DEFAULT)
        vision._DEFAULT["world"] = vision.AnalyticRoad(0.0)
        vision._DEFAULT.pop("analytic", None)
        vision._DEFAULT.pop("camera", None)

    def tearDown(self):
        vision._DEFAULT.clear()
        vision._DEFAULT.update(self._saved)

    def test_road_image_and_bearing(self):
        img = vision.road_image(0.5, 0.0, 0.0, 0.0)
        self.assertEqual(img.shape, (H, W))
        self.assertEqual(vision.road_image(0.5, 0.0, 0.0, 1.0).shape, (H, W))
        b = vision.bearing(img)
        self.assertIsNotNone(b)
        self.assertLess(abs(b), 0.02)
        self.assertEqual(b, vision.bearing(img.tobytes()))
        self.assertIsNone(vision.bearing(np.full((H, W), 25, np.uint8)))

    def test_detect_wide_road_contract(self):
        img = vision.road_image(0.5, 0.0, 0.0, 0.0)
        found = vision.detect_wide_road(img.tobytes(), W, H)
        self.assertIsNotNone(found)
        for name in ("row", "left", "right", "error_px", "near_error_px", "heading_px"):
            self.assertTrue(hasattr(found, name), name)
        self.assertIsNone(vision.detect_wide_road(np.full((H, W), 25, np.uint8).tobytes(), W, H))

    def test_describe_is_honest(self):
        info = vision.describe()
        self.assertFalse(info["verified"])
        self.assertEqual(info["sense_hz"], 25.0)
        self.assertEqual(info["lost_limit"], 3)


class TestScoring(unittest.TestCase):
    def test_route_reference_straight(self):
        route = np.stack([np.linspace(0.0, 2.0, 50), np.zeros(50), np.zeros(50)], axis=-1)
        ref = vision.route_reference(route, 1.0, 0.05, 0.0)
        self.assertAlmostEqual(ref["offset"], 0.05, places=6)
        self.assertAlmostEqual(ref["tangent"], 0.0, places=6)
        self.assertAlmostEqual(ref["target"], -math.atan2(0.05, vision.PREVIEW_M), places=6)
        self.assertAlmostEqual(ref["error"], ref["target"], places=6)

    def test_assess_reports_counts(self):
        world = straight()
        poses = np.array([[0.4 + 0.1 * k, 0.0, 0.0] for k in range(4)])
        stats = vision.assess(world, poses, expect=np.zeros(len(poses)))
        self.assertEqual(stats["frames"], 4)
        self.assertEqual(stats["detections"], 4)
        self.assertEqual(stats["estimates"], 4)
        self.assertLess(stats["median_abs_error"], 0.03)
        self.assertEqual(stats["truth_used"], "scoring only")
        self.assertIsNone(vision.assess(world, poses)["median_abs_error"])

    def test_sample_poses_on_straight(self):
        route = np.stack([np.linspace(0.0, 2.0, 40), np.zeros(40), np.zeros(40)], axis=-1)
        poses = vision.sample_poses(route, 5)
        self.assertEqual(poses.shape, (5, 3))
        self.assertTrue(np.all(np.abs(poses[:, 1] - 0.0) < 1e-9))
        self.assertTrue(np.all(np.abs(poses[:, 2]) < 1e-9))


class TestUnityAsset(unittest.TestCase):
    """真实赛道栅格。缺资产时 skip；这是唯一会读磁盘的用例。"""

    def test_lap_render_and_detect(self):
        path = vision.find_asset()
        if path is None:
            self.skipTest("找不到 unity_track0_lap.npz（设置 ROLLER_TRACK_ASSET 或放回 unity_track/）")
        world = vision.TrackWorld.from_npz(path)
        self.assertIsNotNone(world.route)
        self.assertGreater(world.road.sum(), 100)
        self.assertGreater(float(world.height.max()), 0.10)     # 坡道
        poses = vision.sample_poses(world.route, 16)
        expect = np.array([vision.route_reference(world.route, *p)["error"] for p in poses])
        stats = vision.assess(world, poses, expect=expect)
        print("\nunity_track0 vision assess:", json.dumps(stats, ensure_ascii=False))
        self.assertGreaterEqual(stats["detections"], 4)
        self.assertGreaterEqual(stats["estimates"], 4)
        self.assertLess(stats["median_abs_error"], 0.5)


class TestPerspective(unittest.TestCase):
    """透视自检：文件里的反投影必须与"旋转矩阵导出的正投影"互逆（同一组内参）。

    正投影见模块级 `project()`，它不调用 `vision` 里的任何函数。
    """

    def test_round_trip_many(self):
        mid_v, mid_u = (H - 1) / 2.0, (W - 1) / 2.0
        for pitch_deg in (14.0, 5.0, 25.0):
            cam = vision.Camera(pitch_deg=pitch_deg)
            p = cam.total_pitch()
            for fwd in (0.25, 0.5, 0.9, 1.4):
                for left in (-0.35, -0.10, 0.0, 0.22):
                    u, v = project(fwd, left, cam.height_m, cam.focal, p)
                    row, col = v + mid_v, u + mid_u
                    if not (0 <= row < H and 0 <= col < W):
                        continue
                    got = cam.pixel_to_body(row, col)
                    self.assertIsNotNone(got)
                    self.assertAlmostEqual(got[0], fwd, delta=2e-3, msg=f"{pitch_deg},{fwd},{left}")
                    self.assertAlmostEqual(got[1], left, delta=2e-3, msg=f"{pitch_deg},{fwd},{left}")

    def test_head_yaw_rotates_into_body(self):
        cam = vision.Camera()
        yaw = 0.3
        u, v = project(0.6, 0.1, cam.height_m, cam.focal, cam.total_pitch())
        got = cam.pixel_to_body(v + (H - 1) / 2.0, u + (W - 1) / 2.0, head_yaw=yaw)
        self.assertIsNotNone(got)
        self.assertAlmostEqual(got[0], math.cos(yaw) * 0.6 - math.sin(yaw) * 0.1, delta=2e-3)
        self.assertAlmostEqual(got[1], math.sin(yaw) * 0.6 + math.cos(yaw) * 0.1, delta=2e-3)


def reading_from_points(points, widths_m, cam=None):
    """用正投影把一批本体坐标点 (X 前, Y 左) 变成一条人工 LaneReading。

    估计器只吃 reading，所以这样可以**不依赖栅格**精确构造"只有远场""某几行是
    单边/合并"之类的输入，用来单独验收防护逻辑。`lefts/rights` 按**画面内真实可见**
    的那一段裁到 [0, W-1]，`widths` 也取可见宽度——和检测器的语义一致，构造出来的
    单边行才会走"重建中心"这条路，而不是靠一个不可能的负像素坐标蒙对。
    """
    cam = cam or vision.Camera()
    p = cam.total_pitch()
    c, s = math.cos(p), math.sin(p)
    rows, cols, widths, lefts, rights = [], [], [], [], []
    for (x, y), wm in zip(points, widths_m):
        u, v = project(x, y, cam.height_m, cam.focal, p)
        depth = c * x + s * cam.height_m          # = Zc，与反投影里的深度参数一致
        col = u + MIDDLE
        wpx = float(wm) * cam.focal / depth
        lo = max(0.0, col - 0.5 * wpx)
        hi = min(float(W - 1), col + 0.5 * wpx)
        rows.append(v + (H - 1) / 2.0)
        cols.append(col)
        lefts.append(lo)
        rights.append(hi)
        widths.append(max(1.0, hi - lo))
    k = len(rows) // 2
    return vision.LaneReading(
        row=int(round(rows[0])), left=0, right=0,
        error_px=cols[0] - MIDDLE, near_error_px=cols[0] - MIDDLE,
        heading_px=cols[-1] - cols[0],
        near_row=rows[0], near_center=cols[0],
        mid_row=rows[k], mid_center=cols[k],
        far_row=rows[-1], far_center=cols[-1],
        width_px=widths[k], near_width_px=widths[0], far_width_px=widths[-1],
        n_rows=len(rows), wide_rows=0, edge_rows=0, fork=False,
        rows=tuple(rows), centers=tuple(cols), widths=tuple(widths),
        lefts=tuple(lefts), rights=tuple(rights))


class TestExtrapolationGuards(unittest.TestCase):
    """支撑性防护的**直接**验收：不需要栅格，构造输入即可判定。"""

    def test_far_only_steep_track_is_not_trusted(self):
        """只有 0.9–1.35 m 的远点、且切线 0.52 rad：必须走 fallback。

        用 0.16 m 窄道，保证四条白段都完整落在画面内（不触发单边重建），
        这样这条用例只考"远点外推"一件事：切线 0.52 rad 在直道上不可能，
        近场缺失时不许静默输出。
        """
        xs = [0.90, 1.05, 1.20, 1.35]
        slope = math.tan(0.52)
        reading = reading_from_points([(x, slope * x) for x in xs], [0.16] * 4)
        est = vision.Camera().estimate(reading)
        self.assertIsNotNone(est)
        self.assertGreater(est.near_support_m, vision.NEAR_SUPPORT_M)
        self.assertGreater(abs(est.tangent), 0.30)
        self.assertTrue(est.fallback, "远场大切线必须标 fallback")
        # fallback 的语义是自洽的：报出去的是近场方位角，切线由它反写
        self.assertAlmostEqual(vision.wrap(est.tangent - est.error),
                               math.atan2(est.offset_m, vision.PREVIEW_M), places=6)
        self.assertAlmostEqual(est.error, math.atan(slope), delta=1e-6)
        self.assertLessEqual(abs(est.bearing), vision.BEARING_CLIP)

    def test_width_outliers_are_dropped(self):
        """同一行里米宽偏离基准 3 倍的行（单边/两车道合并）要被剔掉。"""
        xs = [0.35 + 0.04 * i for i in range(12)]
        widths = [0.40] * 12
        for i in (8, 9, 10, 11):
            widths[i] = 1.20
        reading = reading_from_points([(x, 0.0) for x in xs], widths)
        est = vision.Camera().estimate(reading)
        self.assertIsNotNone(est)
        self.assertGreaterEqual(est.dropped_rows, 3)
        self.assertAlmostEqual(est.offset_m, 0.0, delta=0.01)
        self.assertLess(abs(est.tangent), 0.02)

    def test_near_field_straight_is_trusted(self):
        """近场支撑充分时不该降级：横偏 5 cm 要读出 ~5 cm，切线 ~0。"""
        xs = [0.30 + 0.03 * i for i in range(10)]
        reading = reading_from_points([(x, -0.05) for x in xs], [0.4] * 10)
        est = vision.Camera().estimate(reading)
        self.assertIsNotNone(est)
        self.assertFalse(est.fallback)
        self.assertAlmostEqual(est.offset_m, 0.05, delta=0.01)
        self.assertLess(abs(est.tangent), 0.02)

    def test_extrapolation_cap_limits_curvature_backfill(self):
        """远场强弯：回推量被限幅到 EXTRAP_CAP，不会把 |kappa*X_min| 越算越大。"""
        kappa_true = 1.2
        xs = [0.95 + 0.03 * i for i in range(10)]
        pts = [(x, 0.5 * kappa_true * x * x) for x in xs]
        est = vision.Camera().estimate(reading_from_points(pts, [0.4] * 10))
        self.assertIsNotNone(est)
        self.assertLessEqual(abs(est.curvature) * max(est.near_support_m, 1e-6),
                             vision.EXTRAP_CAP + 1e-6)


class TestStartPose(unittest.TestCase):
    """起点 (-0.28, 4.19, +pi/2) 的失效路径回归：单边 + 远点外推。

    该位姿在直道上先后报过 offset=-0.228 / tangent=-0.707（第二轮）和
    tangent=-0.3769 / error=-0.215（第三轮）：几何上不可能由透视算法产生，
    只能是"一行只看见一侧边界"的中点和远点外推。本类用不依赖资产的合成直道
    复现同一机制（近端只看见一条边），并在有资产时回放真位姿。
    """

    START = (-0.28, 4.19, math.pi / 2.0)

    def test_single_edge_straight_keeps_tangent_small(self):
        world = edge_world()
        cam = vision.Camera()
        offset = 0.18                      # 偏左 18 cm：近端右侧边界被裁掉
        img = cam.render(world, 0.5, offset, 0.0)
        reading = vision.detect_lane(img, cam.width, cam.height)
        self.assertIsNotNone(reading)
        self.assertTrue(reading.valid, "远场应该还能取到线")
        self.assertGreater(reading.edge_rows, 0, "近端确实是单边——这就是当初炸的场景")
        est = cam.estimate(reading)
        self.assertIsNotNone(est)
        self.assertLess(abs(est.tangent), 0.20, f"切线外推爆炸：{est.tangent}")
        self.assertAlmostEqual(est.offset_m, offset, delta=0.06)
        self.assertAlmostEqual(est.error, -math.atan2(offset, vision.PREVIEW_M), delta=0.16)

    def test_far_only_patch_is_reported_as_low_confidence(self):
        """只有 3 行远场（最近 1.0 m）时不该装作可信。"""
        xs = [1.00, 1.12, 1.24]
        reading = reading_from_points([(x, 0.22) for x in xs], [0.30] * 3)
        est = vision.Camera().estimate(reading)
        self.assertIsNotNone(est)
        self.assertGreater(est.near_support_m, vision.NEAR_SUPPORT_M)
        self.assertLess(est.confidence, 0.6, "远场只有 3 行却给了高置信度")

    def test_unity_start_pose_is_flagged_not_trusted(self):
        path = vision.find_asset()
        if path is None:
            self.skipTest("没有 unity_track0_lap.npz")
        world = vision.TrackWorld.from_npz(path)
        cam = vision.Camera()
        x, y, yaw = self.START
        img = cam.render(world, x, y, yaw)
        reading = vision.detect_lane(img, cam.width, cam.height)
        est = cam.estimate(reading) if reading is not None else None
        truth = vision.route_reference(world.route, x, y, yaw)
        info = {"pose": list(self.START),
                "reading": None if reading is None else
                {"n_rows": reading.n_rows, "error_px": round(reading.error_px, 2),
                 "width_px": reading.width_px, "wide_rows": reading.wide_rows,
                 "edge_rows": reading.edge_rows, "fork": reading.fork},
                "estimate": None if est is None else
                {"offset": round(est.offset_m, 4), "tangent": round(est.tangent, 4),
                 "error": round(est.error, 4), "conf": round(est.confidence, 3),
                 "near_support": round(est.near_support_m, 3),
                 "dropped": est.dropped_rows, "fallback": est.fallback},
                "truth": {"offset": round(truth["offset"], 4),
                          "error": round(truth["error"], 4)}}
        print("\nSTART regression:", json.dumps(info, ensure_ascii=False))
        if reading is None or est is None:
            self.skipTest("该起点当前无有效读数（记为丢线，不做断言）")
        # 新不变式：大切线必须被标成不可信，绝不能静默输出
        if abs(est.tangent) > 0.25:
            self.assertTrue(est.fallback, "超过 0.25 rad 的切线必须带 fallback 标记")
        self.assertLess(abs(est.error - truth["error"]), 0.60,
                        f"估计误差 {est.error:.3f} 与路线真值 {truth['error']:.3f} 相差过大")
        self.assertGreaterEqual(est.dropped_rows, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

