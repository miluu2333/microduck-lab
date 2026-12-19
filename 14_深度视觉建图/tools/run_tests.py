"""回归测试：没有 pytest 也能跑，失败即非零退出。

    .venv\\Scripts\\python tools\\run_tests.py
    .venv\\Scripts\\python tools\\run_tests.py -k icp      # 只跑名字含 icp 的

每个测试都对应一个曾经踩过的坑（注释里写了），所以它不是形式主义：
改了渲染器/ICP/滤波之后，先跑这个再跑整环。
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from duckvis import proto                                       # noqa: E402
from duckvis import depth as D                                  # noqa: E402
from duckvis.icp import gyro_delta, icp_point_to_plane          # noqa: E402
from duckvis.map2d import OccupancyGrid                         # noqa: E402
from duckvis.pipeline import Pipeline, PipelineConfig           # noqa: E402
from duckvis.sim import (GaitParams, LoopWalker, build_corridor_scene,  # noqa: E402
                         downsample_depth, render)
from duckvis.sources import SourceConfig, SyntheticSource       # noqa: E402
from duckvis.stabilize import AttitudeFilter                    # noqa: E402
from duckvis.types import Intrinsics, Pose                      # noqa: E402

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


# --------------------------------------------------------------------------- #
# 几何与类型
# --------------------------------------------------------------------------- #
@test
def test_intrinsics_scaling():
    """缩放后焦距必须按比例走：4:3 压成 1:1 时 fx≠fy（曾经把垂直视场当 62°）。"""
    a = Intrinsics.from_fov(256, 192, 62.0)
    b = a.scaled(100, 100)
    assert abs(b.fx / b.fy - (100 / 256) / (100 / 192)) < 1e-9, "缩放比例不对"
    assert abs(b.fx - a.fx * 100 / 256) < 1e-9
    c = Intrinsics.from_fov_xy(100, 100, 62.0, 48.3)
    assert c.fy > c.fx * 1.2, "垂直视场更窄时 fy 必须更大"


@test
def test_pose_roundtrip():
    """compose/inverse/look_at/rpy 必须自洽。"""
    p = Pose.look_at((1.0, 2.0, 0.32), np.deg2rad(37.0), np.deg2rad(4.0), np.deg2rad(-3.0))
    q = Pose.look_at((0.5, 1.0, 0.3), np.deg2rad(-110.0), np.deg2rad(-8.0))
    assert np.allclose(p.compose(p.inverse()).R, np.eye(3), atol=1e-9)
    assert np.allclose(p.compose(p.inverse()).t, 0, atol=1e-9)
    roll, pitch, yaw = p.rpy()
    assert abs(np.rad2deg(roll) + 3.0) < 1e-6
    assert abs(np.rad2deg(pitch) - 4.0) < 1e-6
    assert abs(np.rad2deg(yaw) - 37.0) < 1e-6
    # 相对旋转与绝对偏移无关
    rel = p.inverse().compose(q)
    assert abs(np.linalg.norm(rel.t) - np.linalg.norm(p.transform(np.zeros(3)) - q.t)) < 1e-9


@test
def test_render_geometry():
    """渲染器的深度必须能反投影回真实面（曾经把径向距离当 z 深度）。"""
    scene = build_corridor_scene()
    walker = LoopWalker([(1.0, 1.0), (5.0, 1.0), (5.0, 4.0), (1.0, 4.0), (1.0, 1.0)],
                        GaitParams(speed=0.15), seed=3)
    intr = Intrinsics.from_fov(100, 100, 62.0)
    pose = walker.pose_at(3.0)
    _, depth, sem = render(scene, pose, intr, rng=None)
    d = depth.astype(np.float32) / 1000.0
    u, v = np.meshgrid(np.arange(100), np.arange(100))
    P = np.stack([(u - intr.cx) / intr.fx * d, (v - intr.cy) / intr.fy * d, d], -1)
    P = P.reshape(-1, 3) @ pose.R.T + pose.t
    floor = sem.reshape(-1) == -2
    ceil = sem.reshape(-1) == -1
    assert floor.any() and ceil.any()
    assert np.percentile(np.abs(P[floor, 2]), 95) < 0.002, "地面 z 不对"
    assert np.percentile(np.abs(P[ceil, 2] - 2.4), 95) < 0.002, "天花板 z 不对"
    assert P[:, 2].max() < 2.45 and P[:, 2].min() > -0.02, "有点跑到地面/天花板外"


@test
def test_depth_intrinsics_match_render():
    """SyntheticSource 的深度内参必须是 RGB 内参等比缩放（否则天花板高 10%）。"""
    src = SyntheticSource(cfg=SourceConfig(rgb_size=(256, 192), depth_size=(100, 100)), seed=0)
    assert abs(src.intr_depth.fx - src.intr_rgb.fx * 100 / 256) < 1e-9
    assert abs(src.intr_depth.fy - src.intr_rgb.fy * 100 / 192) < 1e-9


# --------------------------------------------------------------------------- #
# IMU 与 ICP
# --------------------------------------------------------------------------- #
@test
def test_attitude_filter_tracks_gyro():
    """给定无噪声陀螺，互补滤波必须精确跟踪相对姿态（曾经符号写反成极限环）。"""
    walker = LoopWalker([(1.0, 1.0), (5.0, 1.0), (5.0, 4.0), (1.0, 4.0), (1.0, 1.0)],
                        GaitParams(speed=0.15), seed=3)
    att = AttitudeFilter()
    R0 = None
    Rg0 = None
    worst = 0.0
    for i in range(120):
        t = i / 15.0
        g, a = walker.gyro_accel(t, 1 / 15.0)
        R = att.update(g, a, 1 / 15.0)
        if R0 is None:
            R0, Rg0 = R.copy(), walker.pose_at(t).R.copy()
        c = (np.trace((R0.T @ R).T @ (Rg0.T @ walker.pose_at(t).R)) - 1) / 2
        worst = max(worst, np.rad2deg(np.arccos(np.clip(c, -1, 1))))
    assert worst < 0.5, f"相对姿态误差 {worst:.2f}° 太大"


@test
def test_icp_recovers_known_transform():
    """ICP 必须能还原已知的小变换。"""
    src = SyntheticSource(cfg=SourceConfig(), seed=3)
    f = next(src.iter_frames(1))
    pts, uv, valid = D.depth_to_cloud(f.depth_m(), src.intr_depth, stride=2)
    nrm, ok = D.cloud_normals(pts, src.intr_depth, stride=2)
    p, n = D.filter_cloud(pts, nrm, ok & valid, max_range=6.0)
    p, n = p.astype(np.float64), n.astype(np.float64)
    assert len(p) > 200, f"点太少 {len(p)}"

    w = np.array([0.3, -0.6, 0.5])
    w = w / np.linalg.norm(w) * np.deg2rad(2.0)
    gt = Pose(Pose.rotvec(w), np.array([0.006, -0.008, 0.0]))
    moved = p @ gt.R.T + gt.t                 # 目标：源被 gt 移动过
    res = icp_point_to_plane(moved, n, p, n, max_iter=25)
    inv = gt.inverse()                        # 把源对齐回目标需要的是逆变换
    ang = res.delta.compose(inv.inverse()).rotation_angle_deg()
    assert np.linalg.norm(res.delta.t - inv.t) < 0.004, "平移恢复误差过大"
    assert ang < 0.5, f"旋转恢复误差 {ang:.2f}°"


@test
def test_icp_prior_keeps_static_still():
    """静止不动时，强平移先验不能凭空造出位移（曾经 CV 先验把噪声积成漂移）。"""
    src = SyntheticSource(cfg=SourceConfig(), seed=3)
    frames = list(src.iter_frames(2))
    def cloud(f):
        p, uv, v = D.depth_to_cloud(f.depth_m(), src.intr_depth, stride=2)
        n, ok = D.cloud_normals(p, src.intr_depth, stride=2)
        a, b = D.filter_cloud(p, n, ok & v, max_range=6.0)
        return a.astype(np.float64), b.astype(np.float64)
    p0, n0 = cloud(frames[0])
    p1, n1 = cloud(frames[0])                 # 同一帧当两帧 → 真值增量恒等
    res = icp_point_to_plane(p1, n1, p0, n0, prior=Pose.identity(), prior_weight=0.2,
                             prior_weight_vec=(1.0, 0.3, 0.03))
    assert np.linalg.norm(res.delta.t) < 0.02, f"静止却动了 {np.linalg.norm(res.delta.t)*1000:.0f} mm"


@test
def test_gyro_delta_sign():
    """gyro_delta 必须给出 +ω·dt（写成 -ω 会把 ICP 往反方向拽）。"""
    w = np.array([0.1, -0.2, 0.3])
    d = gyro_delta(w, 1.0)
    expected = Pose.rotvec(w)                 # dt=1 → exp(ω)
    assert np.allclose(d.R, expected, atol=1e-9)


# --------------------------------------------------------------------------- #
# 协议与地图
# --------------------------------------------------------------------------- #
@test
def test_protocol_roundtrip_and_board_parity():
    """PC 端编解码 + 板端实现必须逐字节一致。"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import board_app

    rng = np.random.default_rng(1)
    jpeg = bytes(rng.integers(0, 256, 321, dtype=np.uint8))
    depth = rng.integers(1, 6000, (100, 100)).astype("<u2")
    gyro, accel = (0.01, -0.02, 0.03), (0.1, -0.2, 9.7)
    quat = (1.0, 0.0, 0.0, 0.0)

    a = board_app.encode(9, 777, jpeg, 320, 240, depth.tobytes(), 100, 100, gyro, accel, quat)
    b = proto.encode_frame(9, 777, jpeg, (320, 240), depth, gyro, accel, quat)
    assert a == b, "板端与 PC 端协议字节不一致"

    d = proto.decode_frame(b)
    assert d["seq"] == 9 and d["ts_ms"] == 777
    assert d["jpeg"] == jpeg
    assert np.array_equal(d["depth_mm"], depth)
    assert d["rgb_w"] == 320 and d["dep_h"] == 100


@test
def test_occupancy_free_and_hit():
    """一条射线：中间格 free、端点格 occupied；命中优先于穿过。"""
    g = OccupancyGrid(bounds=(0.0, 0.0, 3.0, 3.0), res=0.1)
    pw = np.array([[2.0, 1.5, 0.5], [2.5, 1.5, 0.5]])
    g.add_points(pw, 0.5, 1.5, z_min=0.08, z_max=2.25)
    assert g.occupied().sum() >= 1, "端点没被标成障碍"
    p = g.probability()
    r_mid, c_mid = g.world_to_cell(1.2, 1.5)
    assert p[r_mid, c_mid] < 0.5, "路径中间的格子没有变 free"
    # 同一格既被穿过又被命中时，必须是命中
    g2 = OccupancyGrid(bounds=(0.0, 0.0, 3.0, 3.0), res=0.1)
    far = np.array([[2.0, 1.5, 0.5]])
    g2.add_points(far, 0.5, 1.5, z_min=0.08, z_max=2.25)
    g2.add_points(np.array([[1.2, 1.5, 0.5]]), 0.5, 1.5, z_min=0.08, z_max=2.25)
    r, c = g2.world_to_cell(1.2, 1.5)
    assert g2.L[r, c] > 0, "命中格被后面的穿过覆盖了"


@test
def test_map2d_accuracy_on_gt_poses():
    """用真值位姿建图，占据格应该贴着真值墙。"""
    scene = build_corridor_scene()
    walker = LoopWalker([(1.0, 1.0), (5.0, 1.0)], GaitParams(speed=0.15), seed=3)
    src = SyntheticSource(scene=scene, walker=walker, cfg=SourceConfig(fps=15.0), seed=3)
    g = OccupancyGrid(bounds=scene.bounds, res=0.05)
    for f in src.iter_frames(40):
        g.update(f.depth_m(), src.intr_depth, f.gt_pose, stride=2, max_range=4.0)
    ev = g.evaluate(scene.wall_segments())
    assert ev["n_occ"] > 50, f"占据格太少 {ev['n_occ']}"
    assert ev["precision"] > 0.9, f"误检太多 precision={ev['precision']:.2f}"
    assert ev["mean_dev_m"] < 0.03, f"平均偏差 {ev['mean_dev_m']*100:.1f} cm"


@test
def test_floor_plane_height_fix():
    """地面平面必须能测出位姿的 z 偏移（整环 ATE 37 cm → 4 cm 靠的就是它）。

    构造：用真位姿渲染，但拿一个 z 偏了 20 cm 的位姿去反投影，
    拟合出的平面高度应该正好是 0.20 m。
    """
    scene = build_corridor_scene()
    walker = LoopWalker([(1.0, 1.0), (5.0, 1.0)], GaitParams(speed=0.15), seed=3)
    src = SyntheticSource(scene=scene, walker=walker, cfg=SourceConfig(fps=15.0), seed=3)
    f = next(src.iter_frames(1))
    pose_gt = f.gt_pose
    pts, uv, valid = D.depth_to_cloud(f.depth_m(), src.intr_depth, stride=2)
    nrm, ok = D.cloud_normals(pts, src.intr_depth, stride=2)
    p, n = D.filter_cloud(pts, nrm, ok & valid, max_range=6.0)

    pipe = Pipeline(PipelineConfig(bounds=scene.bounds, height_fix=False),
                    src.intr_rgb, src.intr_depth)
    wrong = Pose(pose_gt.R.copy(), pose_gt.t + np.array([0.0, 0.0, 0.20]))
    z = pipe._floor_plane_z(p.astype(np.float64), n.astype(np.float64), wrong)
    assert z is not None, "地面没拟合出来"
    assert abs(z - 0.20) < 0.01, f"平面高度 {z:.3f}，应该 ≈ 0.20"

    z_ok = pipe._floor_plane_z(p.astype(np.float64), n.astype(np.float64), pose_gt)
    assert abs(z_ok) < 0.01, f"正确位姿下平面应在 0，实得 {z_ok:.3f}"


@test
def test_discontinuity_does_not_jump_pose():
    """重连后的第一帧不能拿来做增量：位姿必须原地不动。

    模拟：跑 40 帧正常，然后插入一帧 discontinuity=True（时间戳还倒退 5 s），
    位姿变化应该只来自这一帧自身的正运动，不该出现一个 5 秒的"跳跃"。
    """
    scene = build_corridor_scene()
    walker = LoopWalker([(1.0, 1.0), (5.0, 1.0)], GaitParams(speed=0.15), seed=3)
    src = SyntheticSource(scene=scene, walker=walker, cfg=SourceConfig(fps=15.0), seed=3)
    frames = list(src.iter_frames(60))
    pipe = Pipeline(PipelineConfig(bounds=scene.bounds, init_pose=frames[0].gt_pose,
                                   cmd_speed=0.15), src.intr_rgb, src.intr_depth)
    for f in frames[:40]:
        pipe.step(f)

    before = pipe.pose.t.copy()
    lost_before = pipe.lost_frames
    # 伪造一帧"重连帧"：时间戳倒退、标 discontinuity
    bad = frames[40]
    bad.ts = bad.ts - 5.0
    bad.discontinuity = True
    bad.gt_pose = None
    pipe.step(bad)
    jump = float(np.linalg.norm(pipe.pose.t - before))
    assert jump < 0.05, f"重连帧让位姿跳了 {jump*100:.1f} cm"
    assert pipe.lost_frames == lost_before + 1, "重连帧没有计入 lost_frames"


@test
def test_vlm_http_client_contract():
    """VLM 那一档的 HTTP 客户端必须真的能跑：请求格式、解析、限幅、三种兜底。

    用 tools/mock_vlm_server.py 起一个本地 OpenAI 兼容服务，把
    "客户端 → 请求体 → 响应解析 → 限幅" 这条链完整跑一遍，
    再切到 garbage / error 两种坏响应，确认兜底成"停"而不是抛异常。
    """
    import threading
    import time as _t

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mock_vlm_server as mv
    from duckvis.nav import VLMHttpPolicy
    from duckvis.sim import GaitParams, LoopWalker as LW, build_corridor_scene as bcs

    srv = mv.serve(port=0, mode="ok")
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        src = SyntheticSource(scene=bcs(), walker=LW([(1.0, 1.0), (5.0, 1.0)],
                                                     GaitParams(speed=0.15), seed=3),
                              cfg=SourceConfig(fps=15.0), seed=3)
        f = next(src.iter_frames(1))
        pol = VLMHttpPolicy(base_url=f"http://127.0.0.1:{port}/v1", model="mock", timeout=5.0)

        it = pol.act(f.rgb, f.depth_mm)
        assert it.vx == 0.22 and abs(it.yaw + 0.15) < 1e-6, f"解析不对: {it.to_json()}"
        assert "img=True" in it.reason, f"请求里没带图片: {it.reason}"
        assert 0.0 <= it.latency_ms < 5000

        # 限幅：政策里 vx 上限 0.25、yaw ±0.6
        from duckvis.nav import Intent
        assert Intent(vx=0.9, yaw=2.0).clamped().vx <= 0.25
        assert abs(Intent(vx=0.9, yaw=2.0).clamped().yaw) <= 0.6
        assert Intent(vx=0.05).clamped().vx == 0.0, "死区内的速度应归零"

        mv.CONFIG["mode"] = "garbage"
        it = pol.act(f.rgb)
        assert it.vx == 0.0 and "兜底" in it.reason, f"垃圾响应没兜底: {it.to_json()}"

        mv.CONFIG["mode"] = "error"
        it = pol.act(f.rgb)
        assert it.vx == 0.0 and "兜底" in it.reason, f"500 没兜底: {it.to_json()}"
    finally:
        srv.shutdown()
        srv.server_close()
        _t.sleep(0.05)


@test
def test_depth_dropout_does_not_break_icp():
    """50% 深度丢点下仍要能建图（曾经 30% 就崩：161/300 帧丢失、ATE 1.26 m）。

    根因是法向计算把"邻居缺失"当成"深度跳变"，把缺失旁边的好点也扔了；
    修法是先补洞再差分、跳变只在两侧都有效时判定。
    """
    from duckvis.sources import DegradedSource

    scene = build_corridor_scene()
    walker = LoopWalker([(1.0, 1.0), (5.0, 1.0)], GaitParams(speed=0.15), seed=3)
    base = SyntheticSource(scene=scene, walker=walker, cfg=SourceConfig(fps=15.0), seed=3)
    src = DegradedSource(base, dropout=0.5, seed=3)
    frames = list(src.iter_frames(80))
    pipe = Pipeline(PipelineConfig(bounds=scene.bounds, init_pose=frames[0].gt_pose,
                                   cmd_speed=0.15), base.intr_rgb, base.intr_depth)
    for f in frames:
        pipe.step(f)
    m = pipe.metrics()
    assert m["lost_frames"] <= 2, f"丢点 50% 时丢了 {m['lost_frames']} 帧"
    assert m["ate"]["rmse_m"] < 0.30, f"丢点 50% 时 ATE {m['ate']['rmse_m']*100:.0f} cm"


@test
def test_diagnose_rules_fire_correctly():
    """诊断规则的阈值必须真的能触发——否则真机上它会永远说"没问题"。"""
    from duckvis.diagnose import CRIT, WARN, diagnose

    good = {
        "n_frames": 1000, "lost_frames": 0,
        "ate": {"rmse_xy_m": 0.04, "rmse_z_m": 0.008},
        "map2d": {"precision": 0.92, "recall": 0.88},
        "jitter": {"raw_deg_s": 58.0, "stab_deg_s": 13.0},
        "flow": {"raw": {"mean_px": 14.5}, "stab": {"mean_px": 3.9}},
        "map3d": {"n_points": 300000},
    }
    fs = diagnose(good)
    assert all(f.level != CRIT for f in fs), [f.symptom for f in fs if f.level == CRIT]

    lost = dict(good, lost_frames=200)
    fs = diagnose(lost)
    assert any(f.level == CRIT and "ICP" in f.symptom for f in fs), "丢帧没报警"

    zbad = dict(good, ate={"rmse_xy_m": 0.04, "rmse_z_m": 0.40})
    fs = diagnose(zbad)
    assert any(f.level == CRIT and "垂直" in f.symptom for f in fs), "垂直漂移没报警"

    jbad = dict(good, jitter={"raw_deg_s": 58.0, "stab_deg_s": 52.0})
    fs = diagnose(jbad)
    assert any(f.level == CRIT and "稳像" in f.symptom for f in fs), "稳像失效没报警"

    mbad = dict(good, map2d={"precision": 0.41, "recall": 0.88})
    fs = diagnose(mbad)
    assert any(f.level == WARN and "误检" in f.symptom for f in fs), "地图毛刺没报警"

    empty3d = dict(good, map3d={"n_points": 500})
    fs = diagnose(empty3d)
    assert any("点云只有" in f.symptom for f in fs), "点云为空没报警"


# --------------------------------------------------------------------------- #
# 端到端
# --------------------------------------------------------------------------- #
@test
def test_pipeline_short_run_improves_stability():
    """端到端 60 帧：稳像必须让光流残差明显下降，且 ICP 不丢。"""
    scene = build_corridor_scene()
    walker = LoopWalker([(1.0, 1.0), (5.0, 1.0), (5.0, 4.0), (1.0, 4.0), (1.0, 1.0)],
                        GaitParams(speed=0.15), seed=3)
    src = SyntheticSource(scene=scene, walker=walker, cfg=SourceConfig(fps=15.0), seed=3)
    frames = list(src.iter_frames(60))
    pipe = Pipeline(PipelineConfig(bounds=scene.bounds, init_pose=frames[0].gt_pose,
                                   cmd_speed=0.15, loop_closure=False),
                    src.intr_rgb, src.intr_depth, truth_segments=scene.wall_segments())
    for f in frames:
        pipe.step(f)
    m = pipe.metrics()
    assert m["lost_frames"] == 0, f"ICP 丢了 {m['lost_frames']} 帧"
    assert m["flow"]["stab"]["mean_px"] < 0.5 * m["flow"]["raw"]["mean_px"], "稳像没起作用"
    assert m["ate"]["rmse_m"] < 0.25, f"轨迹误差 {m['ate']['rmse_m']*100:.0f} cm 太大"


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", default="", help="只跑名字含该子串的测试")
    ap.add_argument("-v", action="store_true")
    args = ap.parse_args()

    sel = [t for t in TESTS if args.k in t.__name__]
    if not sel:
        print(f"没有匹配 '{args.k}' 的测试")
        return 2

    failed = 0
    t_all = 0.0
    import time
    for fn in sel:
        t0 = time.perf_counter()
        try:
            fn()
            dt = time.perf_counter() - t0
            t_all += dt
            print(f"PASS  {fn.__name__:44s} {dt*1000:7.0f} ms")
        except AssertionError as exc:
            dt = time.perf_counter() - t0
            t_all += dt
            failed += 1
            print(f"FAIL  {fn.__name__:44s} {dt*1000:7.0f} ms  {exc}")
            if args.v:
                traceback.print_exc()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"ERROR {fn.__name__:44s} {type(exc).__name__}: {exc}")
            if args.v:
                traceback.print_exc()

    print(f"\n{len(sel)-failed}/{len(sel)} 通过，总耗时 {t_all:.1f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
