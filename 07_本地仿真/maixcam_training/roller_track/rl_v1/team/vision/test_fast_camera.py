"""fast_camera.py 的测试：与 numpy 版对拍、批量形状、无 CPU 同步、延迟/丢线/reset。

只在装了 torch 的环境跑；`vision`（numpy 版）作为对拍基准。
本轮未执行，见 REVIEW2.md。
"""
from __future__ import annotations

import inspect
import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import vision  # noqa: E402

try:
    import torch

    import fast_camera as fc  # noqa: E402
except Exception as exc:  # pragma: no cover - 无 torch 时整组 skip
    torch = None
    fast_camera = None
    _IMPORT_ERROR = exc


def torch_required(cls):
    return unittest.skipIf(torch is None, f"torch 不可用: {globals().get('_IMPORT_ERROR')}")(cls)


@torch_required
class TestParity(unittest.TestCase):
    """张量版必须和 numpy 版在同一场景下给出一致的图与方向量。"""

    def test_render_matches_numpy_flat(self):
        world_np = vision.AnalyticRoad(0.0, half_width=0.2)
        world_t = fc.TorchWorld.analytic_road(0.0, 0.2)
        cam_np = vision.Camera()
        cam_t = fc.FastCamera()
        poses = torch.tensor([[0.4 + 0.1 * i, 0.02 * (i % 3 - 1), 0.03 * i]
                              for i in range(6)], dtype=torch.float32)
        img_t = cam_t.render(world_t, poses)
        self.assertEqual(tuple(img_t.shape), (6, 120, 160))
        self.assertEqual(img_t.dtype, torch.uint8)
        agree = 0.0
        for i in range(poses.shape[0]):
            x, y, yaw = (float(v) for v in poses[i])
            img_np = cam_np.render(world_np, x, y, yaw)
            agree += float((torch.from_numpy(img_np).to(torch.uint8) == img_t[i]).float().mean())
        agree /= poses.shape[0]
        self.assertGreater(agree, 0.97, f"渲染对拍一致率只有 {agree:.3f}")
        vals = torch.unique(img_t)
        self.assertTrue(set(vals.tolist()) <= {25, 235})

    def test_estimate_matches_numpy_on_straight(self):
        world_np = vision.AnalyticRoad(0.0, half_width=0.2)
        world_t = fc.TorchWorld.analytic_road(0.0, 0.2)
        cam_np, cam_t = vision.Camera(), fc.FastCamera()
        cases = [(0.5, 0.0, 0.0), (0.6, 0.05, 0.0), (0.7, 0.0, 0.10), (0.8, -0.04, -0.06)]
        poses = torch.tensor(cases, dtype=torch.float32)
        img = cam_t.render(world_t, poses)
        det = cam_t.detect(img)
        est = cam_t.estimate(det)
        for i, (x, y, yaw) in enumerate(cases):
            reading = vision.detect_lane(cam_np.render(world_np, x, y, yaw), 160, 120)
            ref = cam_np.estimate(reading)
            self.assertIsNotNone(ref)
            self.assertAlmostEqual(float(est["offset"][i]), ref.offset_m, delta=0.03)
            self.assertAlmostEqual(float(est["tangent"][i]), ref.tangent, delta=0.05)
            self.assertAlmostEqual(float(est["error"][i]), ref.error, delta=0.08)
            self.assertTrue(bool(est["valid"][i]))


@torch_required
class TestBatch(unittest.TestCase):
    def test_512_envs_small_image(self):
        cam = fc.FastCamera(80, 60)
        world = fc.TorchWorld.analytic_road(0.0, 0.2)
        n = 512
        poses = torch.zeros(n, 3)
        poses[:, 0] = 0.5
        poses[:, 1] = torch.linspace(-0.05, 0.05, n)
        sensor = fc.FastSensor(world, n, cam, latency_range=(0, 4), seed=3)
        out = sensor.step(poses, push=torch.full((n,), 0.4))
        self.assertEqual(tuple(out["command"].shape), (n, 3))
        self.assertTrue(torch.isfinite(out["command"]).all())
        self.assertTrue(bool(out["valid"].any()))
        # env0 在中心线右侧 -> error > 0；env511 在左侧 -> error < 0
        self.assertGreater(float(out["error"][0]), float(out["error"][n - 1]))

    def test_sense_mask_keeps_other_envs(self):
        cam = fc.FastCamera(80, 60)
        world = fc.TorchWorld.analytic_road(0.0, 0.2)
        sensor = fc.FastSensor(world, 4, cam, latency_range=(0, 0), seed=1)
        poses = torch.tensor([[0.5, 0.0, 0.0]] * 4, dtype=torch.float32)
        mask = torch.tensor([True, True, False, False])
        out = sensor.step(poses, sense_mask=mask, push=0.4)
        self.assertEqual(float(out["push"][2]), 0.0)
        self.assertEqual(float(out["push"][3]), 0.0)
        self.assertGreater(float(out["push"][0]), 0.3)


@torch_required
class TestNoSync(unittest.TestCase):
    """热路径里不允许出现会强制同步/回 CPU 的调用。"""

    FORBIDDEN = (".item(", ".cpu(", ".numpy(", ".tolist(", ".detach().item(")

    def test_hot_path_has_no_sync(self):
        hot = [fc.FastCamera.render, fc.FastCamera.scan, fc.FastCamera.detect,
               fc.FastCamera.estimate, fc.FastSensor.step, fc.FastSensor.reset]
        for fn in hot:
            src = inspect.getsource(fn)
            for bad in self.FORBIDDEN:
                self.assertNotIn(bad, src, f"{fn.__qualname__} 含同步调用 {bad}")


@torch_required
class TestState(unittest.TestCase):
    def test_latency_shifts_output(self):
        cam = fc.FastCamera(80, 60)
        world = fc.TorchWorld.analytic_road(0.0, 0.2)
        n = 1
        poses = torch.zeros(8, 3)
        poses[:, 0] = 0.5 + 0.02 * torch.arange(8)
        poses[:, 2] = 0.03 * torch.arange(8)
        fast = fc.FastSensor(world, n, cam, latency_range=(0, 0), seed=2, smoothing=0.0)
        slow = fc.FastSensor(world, n, cam, latency_range=(3, 3), seed=2, smoothing=0.0)
        got_fast = [float(fast.step(poses[k:k + 1])["error"][0]) for k in range(8)]
        got_slow = [float(slow.step(poses[k:k + 1])["error"][0]) for k in range(8)]
        self.assertEqual(int(slow.latency[0]), 3)
        for k in range(1, 8):
            self.assertAlmostEqual(got_slow[k], got_fast[max(0, k - 3)], places=5, msg=f"frame {k}")

    def test_lost_withdraws_push(self):
        cam = fc.FastCamera(80, 60)
        blank = fc.TorchWorld(torch.zeros((80, 80)), torch.zeros((80, 80)),
                              origin=(-0.4, -0.4), step=0.01)
        sensor = fc.FastSensor(blank, 1, cam, latency_range=(0, 0), seed=4)
        out = None
        for _ in range(fc.LOST_LIMIT):
            out = sensor.step(torch.zeros(1, 3), push=torch.full((1,), 0.4))
        self.assertTrue(bool(out["dead"][0]))
        self.assertEqual(float(out["push"][0]), 0.0)
        self.assertEqual(float(out["error"][0]), 0.0)

    def test_local_reset_isolated(self):
        cam = fc.FastCamera(80, 60)
        world = fc.TorchWorld.analytic_road(0.0, 0.2)
        poses = torch.tensor([[0.5, 0.05, 0.02], [0.6, -0.03, -0.02],
                              [0.7, 0.0, 0.0]], dtype=torch.float32)
        a = fc.FastSensor(world, 3, cam, latency_range=(2, 2), seed=5, smoothing=0.0)
        b = fc.FastSensor(world, 3, cam, latency_range=(2, 2), seed=5, smoothing=0.0)
        for _ in range(4):
            a.step(poses)
            b.step(poses)
        a.reset([0])
        out_a, out_b = a.step(poses), b.step(poses)
        for k in (1, 2):
            self.assertEqual(float(out_a["error"][k]), float(out_b["error"][k]))
            self.assertEqual(float(out_a["tangent"][k]), float(out_b["tangent"][k]))
            self.assertEqual(float(out_a["offset"][k]), float(out_b["offset"][k]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
