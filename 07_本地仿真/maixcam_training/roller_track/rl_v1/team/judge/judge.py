"""Independent whole-lap acceptance judge for the MaixCAM Duck roller track.

The judge reads the *real* Unity track reference (the ordered route, the 28
checkpoint indices and the drivable-road raster produced by
``unity_track/build_track_lap.py``) and one candidate lap trace.  It then decides
whether that trace is a valid, physically credible full lap at >= 2 m/s.

What is checked (all gates must pass):

* the reference itself is intact: 28 ordered checkpoints, a closed route, and a
  JSON ``lap_length_m`` consistent with the route arc length;
* data completeness: finite, strictly increasing timestamps, no frame gap over
  the configured limit, enough samples;
* honesty: the run declares camera/vision control, rigid-body/contact dynamics
  and a low-friction surface, and does *not* claim real hardware or use the
  ground-truth route as its control input;
* the pose sequence projected on the route starts at the start line, reaches
  every one of the 28 checkpoints in order, and crosses the finish line once;
* every lap sample is on the road raster, inside the route corridor, and no
  sample jumps ahead in time/distance (anti-teleport / anti-corner-cut);
* no fall evidence, no reverse motion, and a ground mileage consistent with the
  route length (real traveled distance, not displacement);
* effective lap timing from interpolated line crossings (never first-to-last
  log sample), then ``lap_length / lap_seconds >= 2 m/s``;
* stable cruise: at least one 1 s window with mean >= target and bounded
  standard deviation, plus cruise-section P10 speed, coefficient of variation
  and peak-to-peak fluctuation.

The module writes nothing by itself; ``main`` prints a JSON report and only
writes it when ``--out`` is given.  It never edits the reference or any old
baseline.

Unit tests live in ``test_judge.py`` (pseudo trajectories, no simulator).
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

SCHEMA = "microduck.lap_judge.v1"
HERE = Path(__file__).resolve().parent
DEFAULT_TRACK_NPZ = "unity_track0_lap.npz"
DEFAULT_TRACK_JSON = "unity_track0_lap.json"

# Tokens used for the honesty checks.  Matched case-insensitively as substrings.
VISION_TOKENS = ("vision", "camera", "视觉", "相机")
TRUTH_TOKENS = ("ground_truth", "ground truth", "oracle", "truth", "route",
                "known_pose", "odom", "state", "真值", "上帝")
DYN_REJECT = ("kinematic", "cinematic", "teleport", "scripted", "spline",
              "replay", "oracle", "ideal", "no_physics", "no physics",
              "massless", "puppet", "animation", "open_loop", "open-loop")
DYN_ACCEPT = ("unity", "rigid", "rigidbody", "rigid_body", "physics", "mujoco",
              "mjx", "newton", "contact", "friction", "wheel", "articulat",
              "dynamics", "simulation", "simulator")


class JudgeInputError(RuntimeError):
    """The reference track or the candidate trace cannot be judged at all."""


# --------------------------------------------------------------------------- #
# Thresholds
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Thresholds:
    """Acceptance limits.  Every number is a documented assumption, overridable
    from the CLI with ``--set key=value`` so a run's report records what was used.
    """

    target_speed_mps: float = 2.0
    expected_checkpoints: int = 28

    # timing / sampling
    max_frame_gap_s: float = 0.12
    min_samples: int = 40

    # motion sanity
    max_speed_mps: float = 4.5
    max_progress_gap_m: float = 0.50
    corridor_m: float = 0.40
    start_past_line_m: float = 0.05
    checkpoint_radius_m: float = 0.60
    max_backward_total_m: float = 0.15
    max_backward_step_m: float = 0.10
    max_height_residual_m: float = 0.10

    # falls
    fall_tilt_deg: float = 60.0

    # ground mileage
    mileage_min_ratio: float = 0.97
    mileage_max_ratio: float = 1.15

    # honest declarations
    friction_min: float = 0.10
    friction_max: float = 0.50
    min_vision_fraction: float = 0.90
    max_vision_lost_run: int = 2       # 3 consecutive lost frames is invalid

    # stationary / cruise quality
    cruise_window_s: float = 1.0
    cruise_accel_exclude_s: float = 2.0
    p10_speed_mps: float = 1.60
    cruise_max_cv: float = 0.20
    cruise_max_window_std_mps: float = 0.15
    cruise_max_ptp_mps: float = 0.80

    # cross-check of externally declared numbers
    declared_metric_rel_tol: float = 0.02
    lap_length_rel_tol: float = 0.02


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _norm_key(key) -> str:
    return str(key).strip().lower().replace("-", "_").replace(" ", "_").replace(".", "_")


def _clean(value):
    """Convert numpy / Path / non-finite values into JSON-safe objects."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _truthy(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on", "enabled",
                                         "vision", "camera", "视觉")
    if isinstance(value, dict):
        for key in ("approved", "enabled", "active", "used", "real", "value"):
            if key in value:
                return _truthy(value[key])
        return False
    if isinstance(value, (list, tuple)):
        return len(value) > 0
    return False


def _to_float(value):
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        out = float(value)
        return out if math.isfinite(out) else None
    if isinstance(value, str):
        try:
            out = float(value.strip())
        except ValueError:
            return None
        return out if math.isfinite(out) else None
    return None


def _find_value(meta, names):
    """Depth-first search for the first matching key in a metadata dict."""
    if not isinstance(meta, dict):
        return None
    wanted = {_norm_key(n) for n in names}
    stack = [meta]
    seen = set()
    while stack:
        current = stack.pop()
        if not isinstance(current, dict) or id(current) in seen:
            continue
        seen.add(id(current))
        for key, value in current.items():
            if _norm_key(key) in wanted:
                return value
        for value in current.values():
            if isinstance(value, dict):
                stack.append(value)
    return None


def _meta_float(meta, names):
    value = _find_value(meta, names)
    if isinstance(value, dict):
        value = _find_value(value, ["value", "ground", "ground_friction",
                                    "coefficient", "mu", "road"])
    return _to_float(value)


def _pick_value(mapping, names):
    wanted = {_norm_key(n) for n in names}
    for key, value in mapping.items():
        if _norm_key(key) in wanted:
            return value
    return None


def _read_npz(path: Path) -> dict:
    try:
        with np.load(path, allow_pickle=False) as src:
            return {str(key): src[key] for key in src.files}
    except Exception as exc:  # noqa: BLE001 - report any unreadable archive
        raise JudgeInputError(f"无法读取 npz {path}: {exc}") from exc


def _decode_meta(value) -> dict:
    if value is None:
        return {}
    arr = np.asarray(value)
    value = arr.item() if arr.shape == () else arr.tolist()
    if (isinstance(value, list) and len(value) == 1
            and isinstance(value[0], str)):
        value = value[0]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {"note": value}
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    return value if isinstance(value, dict) else {"value": value}


def _deep_merge(base: dict, extra: dict) -> dict:
    out = dict(base) if isinstance(base, dict) else {}
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _cyclic_delta(delta, period: float):
    return (delta + period / 2.0) % period - period / 2.0


def _world_to_pixel(xy, origin, step, shape):
    cols = np.rint((np.asarray(xy)[:, 0] - origin[0]) / step).astype(np.int64)
    rows = np.rint((np.asarray(xy)[:, 1] - origin[1]) / step).astype(np.int64)
    inside = ((cols >= 0) & (cols < shape[1])
              & (rows >= 0) & (rows < shape[0]))
    return cols, rows, inside


def _first_ge(values, level):
    hits = np.flatnonzero(values >= level)
    return int(hits[0]) if hits.size else None


def _interp_crossing(t, pos, values, level, index):
    """Interpolated (time, pose, sample index) where ``values`` crosses ``level``."""
    if index <= 0:
        return float(t[0]), pos[0].copy(), 0
    lo = index - 1
    denom = float(values[index] - values[lo])
    frac = 0.0 if abs(denom) < 1e-12 else float((level - values[lo]) / denom)
    frac = min(max(frac, 0.0), 1.0)
    time = float(t[lo] + frac * (t[index] - t[lo]))
    point = pos[lo] + frac * (pos[index] - pos[lo])
    return time, point, index


def _ground_speed(t, xy):
    """Horizontal speed, central difference (one-sided at the ends)."""
    n = len(t)
    if n == 1:
        return np.zeros(1)
    speed = np.empty(n, dtype=float)
    speed[0] = np.linalg.norm(xy[1] - xy[0]) / max(float(t[1] - t[0]), 1e-9)
    speed[-1] = np.linalg.norm(xy[-1] - xy[-2]) / max(float(t[-1] - t[-2]), 1e-9)
    if n > 2:
        speed[1:-1] = (np.linalg.norm(xy[2:] - xy[:-2], axis=1)
                       / np.maximum(t[2:] - t[:-2], 1e-9))
    return speed


def _progress_speed(t, progress):
    """Along-route ground speed from unwrapped arc progress (m/s).

    Cruise stability must use the same route-arc projection as the lap length
    and the 28-checkpoint progress.  A raw chord/central difference between
    poses aliases at a route self-crossing or a roundabout throat: the two
    branches are close in 2D, the chord collapses, and a single frame looks
    almost stationary even though the robot is cruising.  That exact artefact
    produced the observed 1.96 m/s peak-to-peak false fluctuation.
    """
    n = len(progress)
    if n == 1:
        return np.zeros(1)
    speed = np.empty(n, dtype=float)
    speed[0] = abs(float(progress[1] - progress[0])) / max(float(t[1] - t[0]), 1e-9)
    speed[-1] = abs(float(progress[-1] - progress[-2])) / max(float(t[-1] - t[-2]), 1e-9)
    if n > 2:
        speed[1:-1] = (np.abs(progress[2:] - progress[:-2])
                       / np.maximum(t[2:] - t[:-2], 1e-9))
    return speed


def _max_false_run(mask) -> int:
    best = run = 0
    for value in mask:
        if value:
            run = 0
        else:
            run += 1
            best = max(best, run)
    return best


def _dense_path(xy, max_step: float = 0.02):
    """Interpolate the polyline so the road-mask check also covers the path
    *between* logged frames, not just the samples."""
    xy = np.asarray(xy, dtype=float)
    if len(xy) <= 1:
        return xy
    parts = [xy[0:1]]
    for a, b in zip(xy[:-1], xy[1:]):
        distance = float(np.linalg.norm(b - a))
        count = max(1, int(math.ceil(distance / max(max_step, 1e-6))))
        fractions = np.arange(1, count + 1, dtype=float) / count
        parts.append(a[None, :] + fractions[:, None] * (b - a)[None, :])
    return np.vstack(parts)


# --------------------------------------------------------------------------- #
# Honesty checks
# --------------------------------------------------------------------------- #
def _control_source_text(meta):
    source = _find_value(meta, ["control_source", "control_input", "policy_input",
                                "steering_source", "observation_source",
                                "input_source"])
    return None if source is None else str(source).strip()


def _truth_control(meta):
    """True when the declared control input is ground truth / the route, not a camera."""
    truth = _find_value(meta, ["uses_ground_truth", "ground_truth", "oracle",
                               "truth_control", "known_pose_control"])
    if _truthy(truth):
        return True
    text = _control_source_text(meta)
    if text is None:
        return False
    text = text.lower()
    if any(token in text for token in VISION_TOKENS):
        return False
    return any(token in text for token in TRUTH_TOKENS)


def _vision_evidence(meta):
    if not isinstance(meta, dict) or not meta:
        return False, "缺少 meta/元数据，无法证明视觉控制"
    if _truth_control(meta):
        return False, "声明使用真值/上帝视角或路线位姿，不是视觉控制"
    vision = _find_value(meta, ["vision", "vision_enabled", "camera",
                                "camera_enabled", "use_vision"])
    if isinstance(vision, dict):
        enabled = _find_value(vision, ["enabled", "active", "used", "on"])
        vision = True if enabled is None else enabled
    if vision is not None:
        ok = _truthy(vision)
        if not ok:
            return False, f"显式声明 vision={vision!r}（视觉关闭）"
        return True, f"vision={vision!r}"
    source = _control_source_text(meta)
    if source is not None:
        text = source.lower()
        if any(token in text for token in VISION_TOKENS):
            return True, f"控制来源={source}"
        if any(token in text for token in TRUTH_TOKENS):
            return False, f"控制来源={source}（非视觉）"
    hz = _meta_float(meta, ["vision_hz", "camera_hz"])
    if hz is not None and hz > 0:
        return False, (f"只声明 vision_hz={hz:g}，没有显式 vision/camera/"
                       "control_source=vision，不能证明视觉控制")
    return False, "未声明视觉/相机控制"


def _dynamics_evidence(meta):
    if not isinstance(meta, dict) or not meta:
        return False, "缺少 meta/元数据，无法证明真机刚体动力学"
    value = _find_value(meta, ["dynamics", "physics", "physics_model",
                               "simulator", "engine", "collision_model",
                               "motion_model", "locomotion_model", "sim"])
    if value is None:
        return False, "未声明动力学/仿真器"
    if isinstance(value, dict):
        text = json.dumps(value, ensure_ascii=False, default=str).lower()
    else:
        text = str(value).strip().lower()
    bad = [token for token in DYN_REJECT if token in text]
    if bad:
        return False, f"动力学声明含伪动力学 {bad}: {text[:120]}"
    good = [token for token in DYN_ACCEPT if token in text]
    if not good:
        return False, f"未声明刚体/接触动力学: {text[:120]}"
    return True, f"dynamics={text[:120]}"


def _friction_value(meta):
    for key in ("ground_friction", "road_friction", "surface_friction",
                "ground_mu", "friction_coefficient", "mu", "friction"):
        value = _find_value(meta, [key])
        if value is None:
            continue
        if isinstance(value, dict):
            value = _find_value(value, ["ground", "ground_friction",
                                        "coefficient", "value", "mu", "road"])
        number = _to_float(value)
        if number is not None:
            return number
    return None


def _hardware_claim(meta):
    for key in ("hardware_approved", "real_machine", "real_robot",
                "deployed_hardware", "on_hardware"):
        if _truthy(_find_value(meta, [key])):
            return True, key
    return False, None


def _declared_metrics(meta) -> dict:
    return {
        "lap_s": _meta_float(meta, ["lap_s", "lap_time_s", "lap_time",
                                    "lap_seconds"]),
        "avg_speed_mps": _meta_float(meta, ["avg_speed_mps", "average_speed_mps",
                                            "lap_avg_speed_mps"]),
        "ground_mileage_m": _meta_float(meta, ["ground_mileage_m", "mileage_m",
                                               "path_length_m"]),
    }


# --------------------------------------------------------------------------- #
# Reference track
# --------------------------------------------------------------------------- #
@dataclass
class TrackReference:
    npz_path: Path
    json_path: Path | None
    route: np.ndarray                 # (N, 3) closed route, last links to first
    seg_a: np.ndarray                 # (N, 2) segment start, XY
    seg_d: np.ndarray                 # (N, 2) segment vector, XY
    seg2: np.ndarray                  # (N,) squared 2-D segment length
    seg_len: np.ndarray               # (N,) 3-D segment length
    seg_len_xy: np.ndarray            # (N,) 2-D segment length
    seg_s: np.ndarray                 # (N,) 3-D arc length at segment start
    lap_length_m: float
    lap_length_xy_m: float
    lap_length_3d_m: float
    checkpoint_indices: np.ndarray
    checkpoint_positions: np.ndarray  # (28, 3)
    checkpoint_s: np.ndarray
    checkpoint_offsets_m: np.ndarray  # cyclic from checkpoint 0
    road: np.ndarray                  # (H, W) bool
    origin: np.ndarray                # (2,)
    step: float
    height: np.ndarray | None
    raw_json: dict


def load_reference(npz_path, json_path=None, expected_checkpoints: int = 28,
                   lap_length_rel_tol: float = 0.02) -> TrackReference:
    """Load and validate the Unity track reference.  Raises JudgeInputError."""
    npz_path = Path(npz_path)
    if not npz_path.is_file():
        raise JudgeInputError(f"参考赛道 npz 不存在: {npz_path}")
    data = _read_npz(npz_path)

    route_value = _pick_value(data, ["route", "centerline", "reference_route"])
    if route_value is None:
        raise JudgeInputError(f"{npz_path.name} 缺少 route（真实参考路线）")
    route = np.asarray(route_value, dtype=float)
    if route.ndim != 2 or route.shape[1] not in (2, 3) or route.shape[0] < expected_checkpoints * 2:
        raise JudgeInputError(f"route 形状不合法: {route.shape}")
    if route.shape[1] == 2:
        route = np.column_stack((route, np.zeros(len(route))))
    if not np.all(np.isfinite(route)):
        raise JudgeInputError("route 含 NaN/Inf")

    seg_a = route[:, :2]
    seg_b = np.roll(seg_a, -1, axis=0)
    seg_d = seg_b - seg_a
    seg2 = np.einsum("ij,ij->i", seg_d, seg_d)
    seg_len_xy = np.sqrt(seg2)
    seg_len = np.linalg.norm(np.roll(route, -1, axis=0) - route, axis=1)
    if np.any(seg_len <= 1e-9):
        raise JudgeInputError("route 含零长度线段（重复点）")
    if np.any(seg2 <= 1e-12):
        raise JudgeInputError("route 含二维零长度线段（垂直跳变）")
    seg_s = np.concatenate(([0.0], np.cumsum(seg_len_xy[:-1])))
    lap_length = float(seg_len_xy.sum())
    lap_length_xy = lap_length
    lap_length_3d = float(seg_len.sum())

    road_value = _pick_value(data, ["road", "road_mask", "drivable", "free_space"])
    if road_value is None:
        raise JudgeInputError(f"{npz_path.name} 缺少 road（路面掩码）")
    road = np.asarray(road_value).astype(bool)
    if road.ndim != 2 or road.size == 0:
        raise JudgeInputError(f"road 形状不合法: {road.shape}")

    origin_value = _pick_value(data, ["origin", "grid_origin", "world_origin"])
    step_value = _pick_value(data, ["step", "grid_step", "cell_size"])
    if origin_value is None or step_value is None:
        raise JudgeInputError("缺少 origin/step（路面栅格地理参考）")
    origin = np.asarray(origin_value, dtype=float).reshape(-1)
    if origin.size != 2:
        raise JudgeInputError(f"origin 必须是 2 个数: {origin}")
    step = float(np.asarray(step_value).reshape(-1)[0])
    if not math.isfinite(step) or step <= 0:
        raise JudgeInputError(f"step 非法: {step}")

    height_value = _pick_value(data, ["height", "heightfield", "grade"])
    height = None
    if height_value is not None:
        height = np.asarray(height_value, dtype=float)
        if height.shape != road.shape:
            raise JudgeInputError(f"height 与 road 形状不一致: {height.shape} vs {road.shape}")

    # ---- checkpoints -----------------------------------------------------
    index_value = _pick_value(data, ["checkpoint_indices", "checkpoints_idx",
                                     "checkpoint_index"])
    positions_value = _pick_value(data, ["checkpoints", "checkpoint_positions"])
    if index_value is not None:
        raw = np.asarray(index_value).reshape(-1)
        if not np.issubdtype(raw.dtype, np.number):
            raise JudgeInputError("checkpoint_indices 不是数值数组")
        rounded = np.rint(raw.astype(float))
        if not np.allclose(raw.astype(float), rounded, atol=1e-6):
            raise JudgeInputError("checkpoint_indices 含非整数")
        checkpoint_indices = rounded.astype(np.int64)
    elif positions_value is not None:
        positions = np.asarray(positions_value, dtype=float)
        if positions.ndim != 2 or positions.shape[1] not in (2, 3):
            raise JudgeInputError(f"checkpoints 形状不合法: {positions.shape}")
        if positions.shape[1] == 2:
            positions = np.column_stack((positions, np.zeros(len(positions))))
        diff = positions[:, None, :2] - route[None, :, :2]
        dist = np.linalg.norm(diff, axis=2)
        checkpoint_indices = np.argmin(dist, axis=1).astype(np.int64)
        if np.min(dist, axis=1).max() > 0.30:
            raise JudgeInputError("checkpoints 离参考路线超过 0.30 m")
    else:
        raise JudgeInputError(f"{npz_path.name} 缺少 checkpoint_indices")

    if checkpoint_indices.size != expected_checkpoints:
        raise JudgeInputError(
            f"检查点数量 {checkpoint_indices.size} != {expected_checkpoints}")
    if np.any(checkpoint_indices < 0) or np.any(checkpoint_indices >= len(route)):
        raise JudgeInputError("checkpoint_indices 越界")
    if np.any(np.diff(checkpoint_indices) <= 0):
        raise JudgeInputError("checkpoint_indices 必须严格递增（检查点顺序）")

    checkpoint_positions = route[checkpoint_indices]
    checkpoint_s = seg_s[checkpoint_indices]
    offsets = np.mod(checkpoint_s - checkpoint_s[0], lap_length)
    if offsets[0] > 1e-9:
        raise JudgeInputError("检查点 0 不在 route 起点弧长处")
    if np.any(np.diff(offsets) <= 1e-9):
        raise JudgeInputError("检查点弧长偏移必须严格递增")
    if offsets[-1] >= lap_length - 1e-6:
        raise JudgeInputError("最后一个检查点与终点重叠")

    if positions_value is not None:
        declared_positions = np.asarray(positions_value, dtype=float)
        if (declared_positions.ndim == 2
                and declared_positions.shape[0] == expected_checkpoints
                and declared_positions.shape[1] in (2, 3)):
            if declared_positions.shape[1] == 2:
                declared_positions = np.column_stack(
                    (declared_positions, np.zeros(len(declared_positions))))
            error = np.linalg.norm(
                declared_positions[:, :2] - checkpoint_positions[:, :2], axis=1)
            if error.max() > 0.30:
                raise JudgeInputError("checkpoints 与 checkpoint_indices 不匹配")

    # ---- JSON ------------------------------------------------------------
    raw_json = {}
    json_path = Path(json_path) if json_path is not None else None
    if json_path is not None:
        if not json_path.is_file():
            raise JudgeInputError(f"参考赛道 json 不存在: {json_path}")
        try:
            raw_json = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise JudgeInputError(f"参考赛道 json 解析失败: {exc}") from exc
        declared_count = raw_json.get("checkpoints")
        if declared_count is not None:
            try:
                declared_count = int(declared_count)
            except (TypeError, ValueError) as exc:
                raise JudgeInputError(f"json checkpoints 非法: {declared_count!r}") from exc
            if declared_count != expected_checkpoints:
                raise JudgeInputError(
                    f"json 声明 {declared_count} 个检查点，期望 {expected_checkpoints}")
        declared_lap = _to_float(raw_json.get("lap_length_m"))
        if declared_lap is None:
            raise JudgeInputError("json 缺少 lap_length_m")
        if abs(declared_lap - lap_length) > max(lap_length_rel_tol * lap_length, 0.05):
            raise JudgeInputError(
                f"json lap_length_m={declared_lap:.6f} 与 route 弧长 "
                f"{lap_length:.6f} 不一致")

    # ---- geometry sanity -------------------------------------------------
    cols, rows, inside = _world_to_pixel(route[:, :2], origin, step, road.shape)
    if not np.all(inside) or not np.all(road[rows, cols]):
        raise JudgeInputError("参考路线点不在路面掩码内（基准损坏）")

    return TrackReference(
        npz_path=npz_path,
        json_path=json_path,
        route=route,
        seg_a=seg_a,
        seg_d=seg_d,
        seg2=seg2,
        seg_len=seg_len,
        seg_len_xy=seg_len_xy,
        seg_s=seg_s,
        lap_length_m=float(lap_length),
        lap_length_xy_m=lap_length_xy,
        lap_length_3d_m=lap_length_3d,
        checkpoint_indices=checkpoint_indices,
        checkpoint_positions=checkpoint_positions,
        checkpoint_s=checkpoint_s,
        checkpoint_offsets_m=offsets,
        road=road,
        origin=origin,
        step=step,
        height=height,
        raw_json=raw_json,
    )


# --------------------------------------------------------------------------- #
# Candidate trace
# --------------------------------------------------------------------------- #
@dataclass
class RunTrace:
    path: Path | None
    t: np.ndarray
    pos: np.ndarray                   # (M, 2 or 3)
    fallen: np.ndarray | None
    upright: np.ndarray | None
    quat: np.ndarray | None           # (M, 4) w, x, y, z
    roll: np.ndarray | None
    pitch: np.ndarray | None
    angle_unit: str
    vision_ok: np.ndarray | None
    meta: dict


def _array_from(mapping, names):
    value = _pick_value(mapping, names)
    return None if value is None else np.asarray(value)


def _optional_vector(mapping, names, count, dtype=bool):
    raw = _array_from(mapping, names)
    if raw is None:
        return None
    array = np.asarray(raw).reshape(-1)
    if array.size != count:
        raise JudgeInputError(f"{names[0]} 长度 {array.size} != 采样数 {count}")
    return array.astype(dtype)


def _normalise_pos(mapping, count):
    raw = _array_from(mapping, ["pos", "position", "positions", "xyz", "xy",
                                "base_pos", "root_pos", "pose"])
    if raw is not None:
        pos = np.asarray(raw, dtype=float)
        if pos.ndim != 2:
            raise JudgeInputError(f"pos 形状不合法: {pos.shape}")
        if pos.shape[0] != count and pos.shape[1] == count:
            pos = pos.T
        if pos.shape[0] != count or pos.shape[1] not in (2, 3):
            raise JudgeInputError(f"pos 形状 {pos.shape} 与采样数 {count} 不匹配")
        return pos
    x = _array_from(mapping, ["x", "pos_x", "x_m"])
    y = _array_from(mapping, ["y", "pos_y", "y_m"])
    if x is None or y is None:
        raise JudgeInputError("轨迹缺少 pos 或 x/y")
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    if x.size != count or y.size != count:
        raise JudgeInputError("x/y 长度与时间戳不一致")
    z = _array_from(mapping, ["z", "pos_z", "z_m"])
    if z is None:
        return np.column_stack((x, y))
    z = np.asarray(z, dtype=float).reshape(-1)
    if z.size != count:
        raise JudgeInputError("z 长度与时间戳不一致")
    return np.column_stack((x, y, z))


def load_run(run_path, meta_path=None) -> RunTrace:
    """Load a candidate lap trace from npz or json.  Raises JudgeInputError."""
    run_path = Path(run_path)
    if not run_path.is_file():
        raise JudgeInputError(f"候选轨迹不存在: {run_path}")
    suffix = run_path.suffix.lower()
    external = {}
    if meta_path is not None:
        meta_file = Path(meta_path)
        if not meta_file.is_file():
            raise JudgeInputError(f"meta 文件不存在: {meta_file}")
        try:
            external = json.loads(meta_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise JudgeInputError(f"meta json 解析失败: {exc}") from exc
        if not isinstance(external, dict):
            raise JudgeInputError("meta json 必须是对象")

    if suffix == ".npz":
        data = _read_npz(run_path)
        meta = _decode_meta(_pick_value(data, ["meta", "metadata", "session"]))
    elif suffix == ".json":
        try:
            obj = json.loads(run_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise JudgeInputError(f"轨迹 json 解析失败: {exc}") from exc
        if not isinstance(obj, dict):
            raise JudgeInputError("轨迹 json 必须是对象")
        for wrapper in ("lap", "run", "trace", "data"):
            inner = obj.get(wrapper)
            if isinstance(inner, dict):
                keys = {_norm_key(k) for k in inner}
                if keys & {"t", "time", "timestamps", "pos", "position", "x"}:
                    obj = {**obj, **inner}
                    break
        meta = obj.get("meta") or obj.get("metadata") or {}
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except json.JSONDecodeError:
                meta = {"note": meta}
        if not isinstance(meta, dict):
            meta = {"value": meta}
        data = obj
    else:
        raise JudgeInputError(f"不支持的轨迹格式 {suffix!r}（用 .npz 或 .json）")

    if external:
        meta = _deep_merge(meta, external)

    t_raw = _array_from(data, ["t", "time", "times", "timestamps", "timestamp",
                               "t_s", "time_s", "elapsed_s"])
    if t_raw is None:
        raise JudgeInputError("轨迹缺少时间戳 t")
    t = np.asarray(t_raw, dtype=float).reshape(-1)
    count = t.size
    if count == 0:
        raise JudgeInputError("轨迹为空")
    pos = _normalise_pos(data, count)

    fallen = _optional_vector(data, ["fallen", "fall", "is_fallen",
                                     "fallen_flag"], count)
    upright = _optional_vector(data, ["upright", "is_upright", "stand_flag"], count)

    quat_raw = _array_from(data, ["quat", "quaternion", "orientation",
                                  "quat_wxyz", "quat_xyzw"])
    quat = None
    if quat_raw is not None:
        quat = np.asarray(quat_raw, dtype=float)
        if quat.ndim != 2:
            raise JudgeInputError(f"quat 形状不合法: {quat.shape}")
        if quat.shape[0] != count and quat.shape[1] == count:
            quat = quat.T
        if quat.shape != (count, 4):
            raise JudgeInputError(f"quat 形状 {quat.shape} != ({count}, 4)")
        order = _find_value(meta, ["quat_order", "quaternion_order"])
        order = str(order).strip().lower() if order is not None else "wxyz"
        if order in ("xyzw", "x,y,z,w"):
            quat = quat[:, [3, 0, 1, 2]]

    roll_deg = _array_from(data, ["roll_deg", "roll_degrees"])
    pitch_deg = _array_from(data, ["pitch_deg", "pitch_degrees"])
    if roll_deg is not None:
        roll = np.asarray(roll_deg, dtype=float).reshape(-1)
        pitch = (np.asarray(pitch_deg, dtype=float).reshape(-1)
                 if pitch_deg is not None else None)
        angle_unit = "deg"
    else:
        roll = _array_from(data, ["roll", "roll_rad", "roll_angle"])
        pitch = _array_from(data, ["pitch", "pitch_rad", "pitch_angle"])
        roll = None if roll is None else np.asarray(roll, dtype=float).reshape(-1)
        pitch = None if pitch is None else np.asarray(pitch, dtype=float).reshape(-1)
        angle_unit = "rad"
    if roll is not None and roll.size != count:
        raise JudgeInputError("roll 长度与时间戳不一致")
    if pitch is not None and pitch.size != count:
        raise JudgeInputError("pitch 长度与时间戳不一致")

    vision_ok = _optional_vector(data, ["vision_ok", "camera_ok",
                                        "vision_valid", "vision_detected"], count)
    if vision_ok is None:
        lost = _optional_vector(data, ["vision_lost", "lost", "vision_missing",
                                       "lost_vision"], count)
        if lost is not None:
            vision_ok = ~lost

    return RunTrace(path=run_path, t=t, pos=pos, fallen=fallen, upright=upright,
                    quat=quat, roll=roll, pitch=pitch, angle_unit=angle_unit,
                    vision_ok=vision_ok, meta=meta)


# --------------------------------------------------------------------------- #
# Projection on the reference route
# --------------------------------------------------------------------------- #
def project_sequence(xy, t, ref: TrackReference, th: Thresholds) -> dict:
    """Project each pose onto the route, keeping branch continuity.

    A plain nearest-segment search can flip to the other leg of a roundabout on
    a single noisy sample.  The continuity window rejects such jumps, which also
    makes the checkpoint/progress checks independent of that failure mode.
    """
    count = len(xy)
    period = ref.lap_length_m
    s = np.empty(count)
    lateral = np.empty(count)
    seg = np.empty(count, dtype=np.int64)
    frac = np.empty(count)
    z_ref = np.empty(count)
    prev_s = None
    prev_delta = 0.0

    for i in range(count):
        point = xy[i]
        diff = point - ref.seg_a
        along = np.clip((diff * ref.seg_d).sum(axis=1) / ref.seg2, 0.0, 1.0)
        closest = ref.seg_a + along[:, None] * ref.seg_d
        dist = np.linalg.norm(point - closest, axis=1)
        s_all = np.mod(ref.seg_s + along * ref.seg_len_xy, period)

        if prev_s is None:
            chosen = int(np.argmin(dist))
        else:
            dt_i = max(float(t[i] - t[i - 1]), 1e-6)
            max_forward = max(0.75, th.max_speed_mps * dt_i + 0.05)
            max_back = max(0.15, 1.0 * dt_i)
            delta = _cyclic_delta(s_all - prev_s, period)
            valid = ((delta >= -max_back) & (delta <= max_forward)
                     & (dist <= max(th.corridor_m + 0.15, 0.30)))
            if np.any(valid):
                score = np.where(valid,
                                 dist + 0.10 * np.abs(delta - prev_delta),
                                 np.inf)
                chosen = int(np.argmin(score))
            else:
                chosen = int(np.argmin(dist))

        s[i] = s_all[chosen]
        lateral[i] = dist[chosen]
        seg[i] = chosen
        frac[i] = along[chosen]
        nxt = int((chosen + 1) % len(ref.route))
        z_ref[i] = (ref.route[chosen, 2]
                    + frac[i] * (ref.route[nxt, 2] - ref.route[chosen, 2]))

        if prev_s is not None:
            move = float(_cyclic_delta(s[i] - prev_s, period))
            dt_i = max(float(t[i] - t[i - 1]), 1e-6)
            limit = max(0.75, th.max_speed_mps * dt_i + 0.05)
            if 0.0 <= move <= limit:
                prev_delta = move
        prev_s = float(s[i])

    return {"s": s, "lateral": lateral, "seg": seg, "frac": frac, "z_ref": z_ref}


# --------------------------------------------------------------------------- #
# Report assembly
# --------------------------------------------------------------------------- #
def _finalize(checks, reasons, metrics, ref, trace, th):
    failed = [name for name, entry in checks.items() if not entry["ok"]]
    return {
        "schema": SCHEMA,
        "passed": not failed,
        "verdict": "pass" if not failed else "fail",
        "reasons": reasons,
        "failed_checks": failed,
        "metrics": _clean(metrics),
        "checks": _clean(checks),
        "reference": {
            "npz": str(ref.npz_path),
            "json": str(ref.json_path) if ref.json_path is not None else None,
            "route_points": int(len(ref.route)),
            "checkpoints": int(len(ref.checkpoint_indices)),
            "lap_length_m": round(ref.lap_length_m, 6),
            "lap_length_xy_m": round(ref.lap_length_xy_m, 6),
            "lap_length_3d_m": round(ref.lap_length_3d_m, 6),
            "json_lap_length_m": ref.raw_json.get("lap_length_m"),
            "checkpoint_offsets_m": [round(float(v), 6)
                                     for v in ref.checkpoint_offsets_m],
            "road_shape": [int(v) for v in ref.road.shape],
            "grid_origin_m": [float(v) for v in ref.origin],
            "grid_step_m": float(ref.step),
        },
        "inputs": {
            "run": str(trace.path) if trace.path is not None else None,
            "meta_keys": sorted(_norm_key(k) for k in (trace.meta or {}).keys()),
        },
        "thresholds": asdict(th),
    }


def judge(trace: RunTrace, ref: TrackReference,
          th: Thresholds = Thresholds()) -> dict:
    """Judge one candidate lap.  Returns a JSON-ready report dict."""
    checks = {}
    reasons = []
    metrics = {}

    def record(name, ok, detail, value=None, limit=None):
        entry = {"ok": bool(ok), "detail": detail}
        if value is not None:
            entry["value"] = value
        if limit is not None:
            entry["limit"] = limit
        checks[name] = entry
        if not ok:
            reasons.append(f"{name}: {detail}")

    meta = trace.meta if isinstance(trace.meta, dict) else {}

    # ---- honesty declarations -------------------------------------------
    ok_vision, detail_vision = _vision_evidence(meta)
    record("vision_declared", ok_vision, detail_vision)
    uses_truth = _truth_control(meta)
    record("ground_truth_control", not uses_truth,
           "未使用真值/上帝视角" if not uses_truth else "声明使用真值/路线位姿控制")
    ok_dyn, detail_dyn = _dynamics_evidence(meta)
    record("dynamics_declared", ok_dyn, detail_dyn)
    friction = _friction_value(meta)
    friction_ok = (friction is not None
                   and th.friction_min <= friction <= th.friction_max)
    record("friction_declared", friction_ok,
           f"路面摩擦系数 {friction!r}，期望 [{th.friction_min:g}, {th.friction_max:g}]",
           value=friction, limit=[th.friction_min, th.friction_max])
    hardware, hardware_key = _hardware_claim(meta)
    record("simulation_only", not hardware,
           "未声明真机" if not hardware else f"声明了真机/上机字段 {hardware_key}")

    # ---- basic data ------------------------------------------------------
    t = np.asarray(trace.t, dtype=float).reshape(-1)
    pos = np.asarray(trace.pos, dtype=float)
    count = t.size
    metrics.update(samples=int(count))

    enough = count >= max(th.min_samples, 2)
    record("samples_present", enough,
           f"采样数 {count}，最少 {max(th.min_samples, 2)}",
           value=count, limit=max(th.min_samples, 2))
    finite = bool(np.all(np.isfinite(t)) and np.all(np.isfinite(pos)))
    dt = np.diff(t)
    monotonic = bool(dt.size > 0 and np.all(dt > 0))
    timestamps_ok = bool(finite and monotonic)
    record("timestamps_valid", timestamps_ok,
           "时间戳严格递增且全部有限" if timestamps_ok
           else "时间戳非有限、重复或不递增")
    if not timestamps_ok or count < 2:
        # No usable timeline, but a raw off-road excursion must still be
        # reported rather than hidden by this early return.
        if count >= 1 and bool(np.all(np.isfinite(pos[:, :2]))):
            raw_dense = _dense_path(pos[:, :2], max_step=0.02)
            cols, rows, inside = _world_to_pixel(raw_dense, ref.origin,
                                                 ref.step, ref.road.shape)
            on_road = np.zeros(len(raw_dense), dtype=bool)
            on_road[inside] = ref.road[rows[inside], cols[inside]]
            off_road = int((~on_road).sum())
            record("road_mask", off_road == 0,
                   f"时间戳无效，仍检查原始路径：{off_road} 个路径点离开路面掩码",
                   value=off_road, limit=0)
            metrics["road_off_samples"] = off_road
        return _finalize(checks, reasons, metrics, ref, trace, th)

    median_dt = float(np.median(dt))
    metrics.update(median_dt_s=median_dt,
                   trace_duration_s=float(t[-1] - t[0]))

    # ---- route projection ------------------------------------------------
    xy = pos[:, :2]
    projected = project_sequence(xy, t, ref, th)
    s = projected["s"]
    lateral = projected["lateral"]
    period = ref.lap_length_m
    p = np.empty(count)
    p[0] = float(_cyclic_delta(s[0] - ref.checkpoint_s[0], period))
    if count > 1:
        p[1:] = p[0] + np.cumsum(_cyclic_delta(np.diff(s), period))
    start_progress = float(p[0])
    metrics["start_progress_m"] = start_progress

    # ---- start line ------------------------------------------------------
    t_start = None
    pos_start = None
    i_start = 0
    start_ok = False
    if start_progress < 0.0:
        index = _first_ge(p, 0.0)
        if index is None:
            detail = "轨迹未跨过起跑线"
        else:
            t_start, pos_start, i_start = _interp_crossing(t, pos, p, 0.0, index)
            start_ok = True
            detail = f"起跑线前 {abs(start_progress):.3f} m，跨线于 t={t_start:.3f} s"
    elif start_progress <= th.start_past_line_m:
        t_start = float(t[0])
        pos_start = pos[0].copy()
        i_start = 0
        start_ok = True
        detail = f"起点在起跑线上（+{start_progress:.3f} m）"
    else:
        detail = (f"起点已在起跑线后 {start_progress:.3f} m，"
                  f"超过 {th.start_past_line_m:g} m，不能证明有效计时")
    record("start_crossing", start_ok, detail,
           value=start_progress, limit=[-period / 2, th.start_past_line_m])

    # ---- finish line -----------------------------------------------------
    finish_eps = 1e-4
    t_finish = None
    pos_finish = None
    i_finish = None
    finish_ok = False
    if start_ok:
        index = _first_ge(p, period - finish_eps)
        if index is None:
            detail = f"整圈进度只到 {p[-1]:.3f} / {period:.3f} m，未过终点"
        else:
            t_finish, pos_finish, i_finish = _interp_crossing(
                t, pos, p, period, index)
            finish_distance = float(np.linalg.norm(
                pos_finish[:2] - ref.checkpoint_positions[0, :2]))
            finish_ok = finish_distance <= th.checkpoint_radius_m
            detail = (f"过终点 t={t_finish:.3f} s，距起终点 "
                      f"{finish_distance:.3f} m")
    else:
        detail = "无有效起点，不检查终点"
    record("finish_crossing", finish_ok, detail,
           value=float(p[-1]), limit=period - finish_eps)

    # Boundary checks run on every sample we can attribute to the lap, BEFORE
    # any early return.  A missing finish or a bad timing must never hide an
    # off-road excursion, a fall or a lost-vision stretch.
    check_end = (i_finish if (start_ok and finish_ok and i_finish is not None)
                 else count - 1)
    boundary_start = i_start if start_ok else 0
    if check_end < boundary_start:
        check_end = boundary_start
    lap_index = np.arange(boundary_start, check_end + 1)

    # ---- road mask and corridor (sample + between-frame interpolation) --
    lap_xy = xy[lap_index]
    dense_xy = _dense_path(lap_xy, max_step=0.02)
    cols, rows, inside = _world_to_pixel(dense_xy, ref.origin, ref.step,
                                         ref.road.shape)
    on_road = np.zeros(len(dense_xy), dtype=bool)
    on_road[inside] = ref.road[rows[inside], cols[inside]]
    off_road = int((~on_road).sum())
    record("road_mask", off_road == 0,
           f"整圈（含帧间插值）{off_road} 个路径点离开路面掩码",
           value=off_road, limit=0)

    max_lateral = float(np.max(lateral[lap_index]))
    record("lateral_corridor", max_lateral <= th.corridor_m,
           f"最大路线横偏 {max_lateral:.3f} m，上限 {th.corridor_m:g} m",
           value=max_lateral, limit=th.corridor_m)

    # ---- height consistency --------------------------------------------
    if pos.shape[1] >= 3:
        residual = pos[lap_index, 2] - projected["z_ref"][lap_index]
        mount_height = float(np.median(residual))
        peak = float(np.max(np.abs(residual - mount_height)))
        record("height_consistency", peak <= th.max_height_residual_m,
               f"扣除安装高度 {mount_height:+.3f} m 后最大高度偏差 {peak:.3f} m",
               value=peak, limit=th.max_height_residual_m)
    else:
        record("height_consistency", True, "轨迹未提供 z，跳过高度一致性检查")

    # ---- falls ----------------------------------------------------------
    fall_evidence = False
    lap_fallen = np.zeros(len(lap_index), dtype=bool)
    max_tilt = None
    if trace.fallen is not None:
        fall_evidence = True
        lap_fallen |= trace.fallen[lap_index].astype(bool)
    if trace.upright is not None:
        fall_evidence = True
        lap_fallen |= ~trace.upright[lap_index].astype(bool)
    if trace.quat is not None:
        fall_evidence = True
        quat = trace.quat[lap_index]
        w, x, y, z = quat.T
        up = 1.0 - 2.0 * (x * x + y * y)
        tilt = np.degrees(np.arccos(np.clip(up, -1.0, 1.0)))
        max_tilt = float(np.max(tilt))
        lap_fallen |= tilt > th.fall_tilt_deg
    if trace.roll is not None:
        fall_evidence = True
        roll = trace.roll[lap_index]
        if trace.angle_unit == "deg" or np.nanmax(np.abs(roll)) > 2 * math.pi + 0.5:
            roll = np.deg2rad(roll)
        lap_fallen |= np.abs(roll) > math.radians(th.fall_tilt_deg)
    if trace.pitch is not None:
        fall_evidence = True
        pitch = trace.pitch[lap_index]
        if trace.angle_unit == "deg" or np.nanmax(np.abs(pitch)) > 2 * math.pi + 0.5:
            pitch = np.deg2rad(pitch)
        lap_fallen |= np.abs(pitch) > math.radians(th.fall_tilt_deg)
    record("fall_evidence", fall_evidence,
           "有跌倒证据（fallen/upright/quat/roll-pitch）" if fall_evidence
           else "数据缺失：没有 fallen/upright/四元数/roll-pitch 跌倒证据")
    falls = int(lap_fallen.sum())
    record("falls", fall_evidence and falls == 0,
           f"整圈跌倒采样 {falls}" if fall_evidence else "缺少跌倒证据，不能判定未跌倒",
           value=falls, limit=0)

    # ---- vision frame validity (strict: flags are mandatory) -----------
    if trace.vision_ok is not None:
        vision = trace.vision_ok[lap_index].astype(bool)
        fraction = float(vision.mean())
        worst_run = _max_false_run(vision)
        vision_frame_ok = (fraction >= th.min_vision_fraction
                           and worst_run <= th.max_vision_lost_run)
        record("vision_frames", vision_frame_ok,
               f"视觉有效率 {fraction:.3f}，最长连续丢线 {worst_run} 帧",
               value={"fraction": fraction, "max_lost_run": worst_run},
               limit={"fraction": th.min_vision_fraction,
                      "max_lost_run": th.max_vision_lost_run})
    else:
        record("vision_frames", False,
               "数据缺失：轨迹未提供逐帧 vision_ok/vision_lost，"
               "无法证明逐帧视觉有效性")

    metrics.update({"max_lateral_m": max_lateral,
                    "road_off_samples": off_road,
                    "falls": falls,
                    "max_tilt_deg": max_tilt})

    if not start_ok or not finish_ok or i_finish is None:
        return _finalize(checks, reasons, metrics, ref, trace, th)

    lap_s = float(t_finish - t_start)
    timing_ok = lap_s > 0.0
    record("effective_timing", timing_ok,
           f"有效计时 {lap_s:.3f} s（起终点插值）" if timing_ok
           else f"有效计时非正: {lap_s}",
           value=lap_s)
    if not timing_ok:
        return _finalize(checks, reasons, metrics, ref, trace, th)

    # ---- frame gaps over the timed lap ----------------------------------
    # If the trace starts before the line, include the interval that straddles
    # the start crossing; a hole exactly at the start would otherwise let an
    # interpolated timing skip missing data.
    gap_start = max(i_start - 1, 0) if start_progress < 0.0 else i_start
    lap_dt = np.diff(t[gap_start:i_finish + 1])
    max_gap = float(lap_dt.max()) if lap_dt.size else 0.0
    gaps_ok = max_gap <= th.max_frame_gap_s
    record("frame_gaps", gaps_ok,
           f"整圈最大帧间隔 {max_gap:.4f} s"
           + ("" if gaps_ok else f" > {th.max_frame_gap_s:g} s（缺帧）"),
           value=max_gap, limit=th.max_frame_gap_s)

    # ---- 28 checkpoints, in order, before the finish --------------------
    offsets = ref.checkpoint_offsets_m
    checkpoint_ok = True
    missing = None
    order_ok = True
    checkpoint_times = [float(t_start)]
    checkpoint_dists = []
    for k in range(1, len(offsets)):
        level = float(offsets[k])
        index = _first_ge(p, level)
        if index is None or index > i_finish:
            checkpoint_ok = False
            missing = k
            break
        tk, point, _ = _interp_crossing(t, pos, p, level, index)
        if tk <= checkpoint_times[-1] - 1e-9:
            order_ok = False
        checkpoint_times.append(tk)
        checkpoint_dists.append(float(np.linalg.norm(
            point[:2] - ref.checkpoint_positions[k, :2])))
    passed = len(checkpoint_times)
    record("checkpoint_count", passed == len(offsets),
           f"按序通过 {passed}/{len(offsets)} 个检查点"
           + ("" if passed == len(offsets) else f"，首个缺失为 #{missing}"),
           value=passed, limit=len(offsets))
    record("checkpoint_order", checkpoint_ok and order_ok,
           "28 个检查点按序通过且都发生在终点前" if (checkpoint_ok and order_ok)
           else f"检查点顺序/覆盖失败（首个缺失 #{missing}）")
    max_checkpoint_distance = max(checkpoint_dists) if checkpoint_dists else None
    proximity_ok = (max_checkpoint_distance is not None
                    and max_checkpoint_distance <= th.checkpoint_radius_m)
    record("checkpoint_proximity", proximity_ok,
           f"检查点最大横距 {max_checkpoint_distance!r} m"
           if max_checkpoint_distance is not None else "没有可用的检查点通过点",
           value=max_checkpoint_distance, limit=th.checkpoint_radius_m)

    # ---- jumps and reverse ---------------------------------------------
    dp = np.diff(p[lap_index])
    if dp.size:
        step_dist = np.linalg.norm(np.diff(pos[lap_index, :2], axis=0), axis=1)
        speeds = step_dist / np.maximum(np.diff(t[lap_index]), 1e-9)
        max_step_speed = float(speeds.max())
        max_progress_gap = float(dp.max())
    else:
        max_step_speed = 0.0
        max_progress_gap = 0.0
    jump_ok = (max_step_speed <= th.max_speed_mps
               and max_progress_gap <= th.max_progress_gap_m)
    record("anti_jump", jump_ok,
           f"最大单帧速度 {max_step_speed:.3f} m/s，最大进度跳变 "
           f"{max_progress_gap:.3f} m（拒绝瞬移/切弯）",
           value={"max_step_speed_mps": max_step_speed,
                  "max_progress_gap_m": max_progress_gap},
           limit={"max_step_speed_mps": th.max_speed_mps,
                  "max_progress_gap_m": th.max_progress_gap_m})

    negative = dp[dp < 0.0]
    backward_total = float(-negative.sum()) if negative.size else 0.0
    backward_step = float(-negative.min()) if negative.size else 0.0
    reverse_ok = (backward_total <= th.max_backward_total_m
                  and backward_step <= th.max_backward_step_m)
    record("reverse_motion", reverse_ok,
           f"累计回退 {backward_total:.3f} m，单帧回退 {backward_step:.3f} m",
           value={"total_m": backward_total, "step_m": backward_step},
           limit={"total_m": th.max_backward_total_m,
                  "step_m": th.max_backward_step_m})

    # ---- real ground mileage -------------------------------------------
    # Ground mileage is the horizontal distance actually travelled on the
    # surface, excluding vertical body bob (z is checked separately).  The
    # ramp height contributes <0.2 % to this route, well inside the tolerance.
    parts = [pos_start.reshape(1, -1)]
    if i_finish > i_start:
        parts.append(pos[i_start:i_finish])
    parts.append(pos[i_finish:i_finish + 1])
    parts.append(pos_finish.reshape(1, -1))
    travelled = np.vstack(parts)
    mileage = float(np.linalg.norm(np.diff(travelled[:, :2], axis=0),
                                   axis=1).sum())
    reference_length = ref.lap_length_m
    mileage_basis = "horizontal"
    mileage_ratio = mileage / reference_length if reference_length > 0 else None
    mileage_ok = (mileage_ratio is not None
                  and th.mileage_min_ratio <= mileage_ratio <= th.mileage_max_ratio)
    record("ground_mileage", mileage_ok,
           f"真实地面里程 {mileage:.3f} m / 路线 {reference_length:.3f} m "
           f"= {mileage_ratio:.3f}（{mileage_basis}），允许 "
           f"[{th.mileage_min_ratio:g}, {th.mileage_max_ratio:g}]",
           value=mileage, limit={"ratio_min": th.mileage_min_ratio,
                                 "ratio_max": th.mileage_max_ratio})

    # ---- lap average speed ---------------------------------------------
    average_speed = ref.lap_length_m / lap_s
    speed_ok = average_speed >= th.target_speed_mps
    record("lap_average_speed", speed_ok,
           f"{ref.lap_length_m:.3f} m / {lap_s:.3f} s = {average_speed:.3f} m/s"
           f"（目标 >= {th.target_speed_mps:g} m/s）",
           value=average_speed, limit=th.target_speed_mps)

    # ---- stable cruise --------------------------------------------------
    # Along-route speed (not raw chord speed): see _progress_speed().
    speed = _progress_speed(t, p)
    body_mask = ((t >= t_start + th.cruise_accel_exclude_s)
                 & (t <= t_finish))
    body_speed = speed[body_mask]
    body_time = t[body_mask]
    p10 = None
    cv = None
    peak_to_peak = None
    best_window = None
    window_found = False
    if body_speed.size >= 5:
        p10 = float(np.percentile(body_speed, 10))
        mean_speed = float(body_speed.mean())
        std_speed = float(body_speed.std())
        cv = std_speed / mean_speed if mean_speed > 0 else None
        peak_to_peak = float(body_speed.max() - body_speed.min())
        for i in range(body_speed.size):
            j = int(np.searchsorted(body_time,
                                    body_time[i] + th.cruise_window_s,
                                    side="right"))
            if j - i < 3:
                continue
            if body_time[j - 1] - body_time[i] < th.cruise_window_s - 0.5 * median_dt:
                continue
            window = body_speed[i:j]
            window_mean = float(window.mean())
            window_std = float(window.std())
            stats = {"start_s": float(body_time[i]),
                     "mean_mps": window_mean, "std_mps": window_std,
                     "min_mps": float(window.min()),
                     "max_mps": float(window.max())}
            if best_window is None or window_mean > best_window["mean_mps"]:
                best_window = stats
            if (window_mean >= th.target_speed_mps
                    and window_std <= th.cruise_max_window_std_mps):
                window_found = True

    record("cruise_window", window_found,
           f"找到 1 s 巡航窗口（均值>={th.target_speed_mps:g} m/s，"
           f"标准差<={th.cruise_max_window_std_mps:g} m/s）" if window_found
           else "没有满足条件的 1 s 稳定巡航窗口",
           value=best_window)
    p10_ok = p10 is not None and p10 >= th.p10_speed_mps
    record("p10_speed", p10_ok,
           f"巡航段 P10 速度 {p10!r} m/s（下限 {th.p10_speed_mps:g}）"
           if p10 is not None else "巡航段太短，无法计算 P10",
           value=p10, limit=th.p10_speed_mps)
    fluctuation_ok = (cv is not None and peak_to_peak is not None
                      and cv <= th.cruise_max_cv
                      and peak_to_peak <= th.cruise_max_ptp_mps)
    record("speed_fluctuation", fluctuation_ok,
           f"巡航段 CV={cv!r}，峰峰差 {peak_to_peak!r} m/s",
           value={"cv": cv, "peak_to_peak_mps": peak_to_peak},
           limit={"cv": th.cruise_max_cv,
                  "peak_to_peak_mps": th.cruise_max_ptp_mps})

    # ---- declared metrics cross-check ----------------------------------
    declared = _declared_metrics(meta)
    mismatches = []
    computed = {
        "lap_s": lap_s,
        "avg_speed_mps": average_speed,
        "ground_mileage_m": mileage,
    }
    for key, value in declared.items():
        if value is None:
            continue
        expected = computed[key]
        if abs(value - expected) > max(th.declared_metric_rel_tol * abs(expected), 1e-6):
            mismatches.append(f"{key}: 声明 {value:.6f} vs 实测 {expected:.6f}")
    record("declared_metrics", not mismatches,
           "外部声明指标与轨迹一致" if not mismatches
           else "；".join(mismatches))

    # ---- reported metrics ----------------------------------------------
    metrics.update({
        "lap_s": lap_s,
        "lap_average_speed_mps": average_speed,
        "lap_length_m": ref.lap_length_m,
        "ground_mileage_m": mileage,
        "mileage_ratio": mileage_ratio,
        "mileage_basis": mileage_basis,
        "max_lateral_m": max_lateral,
        "max_step_speed_mps": max_step_speed,
        "max_progress_gap_m": max_progress_gap,
        "backward_total_m": backward_total,
        "backward_step_m": backward_step,
        "checkpoints_passed": passed,
        "checkpoint_times_s": checkpoint_times,
        "max_checkpoint_distance_m": max_checkpoint_distance,
        "road_off_samples": off_road,
        "falls": falls,
        "max_tilt_deg": max_tilt,
        "p10_speed_mps": p10,
        "speed_cv": cv,
        "speed_ptp_mps": peak_to_peak,
        "speed_basis": "route_progress",
        "best_cruise_window": best_window,
        "declared": declared,
        "finish_progress_m": float(p[i_finish]),
    })
    return _finalize(checks, reasons, metrics, ref, trace, th)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _default_track_paths():
    candidates = []
    if len(HERE.parents) > 3:
        # rl_v1/team/judge -> .../maixcam_training/unity_track
        candidates.append(HERE.parents[3] / "unity_track")
    # TASK contract: ../../unity_track relative to the rl_v1 working directory.
    candidates.append(Path.cwd() / ".." / ".." / "unity_track")
    candidates.append(HERE.parents[1] / "unity_track")
    for folder in candidates:
        if (folder / DEFAULT_TRACK_NPZ).is_file():
            return folder / DEFAULT_TRACK_NPZ, folder / DEFAULT_TRACK_JSON
    folder = candidates[0]
    return folder / DEFAULT_TRACK_NPZ, folder / DEFAULT_TRACK_JSON


def _parse_overrides(pairs, base: Thresholds):
    overrides = {}
    for item in pairs or []:
        key, separator, text = str(item).partition("=")
        key = key.strip()
        if not separator or key not in Thresholds.__dataclass_fields__:
            raise JudgeInputError(f"未知阈值覆盖 {item!r}")
        current = getattr(base, key)
        try:
            if isinstance(current, bool):
                value = text.strip().lower() in ("1", "true", "yes", "on")
            elif isinstance(current, int):
                value = int(text)
            elif isinstance(current, float):
                value = float(text)
            else:
                value = text
        except ValueError as exc:
            raise JudgeInputError(f"阈值 {key} 的值非法: {text!r}") from exc
        overrides[key] = value
    return replace(base, **overrides) if overrides else base


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="MaixCAM Duck 整圈独立验收（>=2 m/s、Unity 原赛道）")
    parser.add_argument("run", nargs="?", default=None,
                        help="候选整圈轨迹 .npz 或 .json（也可用 --run）")
    parser.add_argument("--run", dest="run_flag", default=None,
                        help="候选整圈轨迹 .npz 或 .json")
    parser.add_argument("--track-npz", default=None,
                        help="参考赛道 npz（默认 ../../unity_track/unity_track0_lap.npz）")
    parser.add_argument("--track-json", default=None,
                        help="参考赛道 json（默认同目录 unity_track0_lap.json）")
    parser.add_argument("--meta", default=None,
                        help="额外元数据 json（与轨迹内 meta 深合并）")
    parser.add_argument("--out", default=None,
                        help="报告输出路径；缺省只打印 JSON 到 stdout")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="覆盖 Thresholds 字段，可重复")
    args = parser.parse_args(argv)

    run_path = args.run_flag or args.run
    if not run_path:
        print(json.dumps({"schema": SCHEMA, "passed": False,
                          "fatal": "缺少候选轨迹（--run 或位置参数）"},
                         ensure_ascii=False, indent=2))
        return 2

    try:
        thresholds = _parse_overrides(args.set, Thresholds())
    except JudgeInputError as exc:
        print(json.dumps({"schema": SCHEMA, "passed": False, "fatal": str(exc)},
                         ensure_ascii=False, indent=2))
        return 2

    track_npz = Path(args.track_npz) if args.track_npz else None
    track_json = Path(args.track_json) if args.track_json else None
    if track_npz is None:
        track_npz, default_json = _default_track_paths()
        if track_json is None:
            track_json = default_json
    elif track_json is None:
        sibling = track_npz.with_suffix(".json")
        track_json = sibling if sibling.is_file() else None

    report = None
    code = 2
    try:
        reference = load_reference(track_npz, track_json,
                                   thresholds.expected_checkpoints,
                                   thresholds.lap_length_rel_tol)
        trace = load_run(run_path, args.meta)
        report = judge(trace, reference, thresholds)
        code = 0 if report["passed"] else 1
    except JudgeInputError as exc:
        report = {
            "schema": SCHEMA,
            "passed": False,
            "verdict": "fail",
            "fatal": str(exc),
            "reasons": [str(exc)],
            "failed_checks": ["input"],
            "metrics": {},
            "checks": {},
            "reference": {},
            "inputs": {"run": str(run_path), "track_npz": str(track_npz),
                       "track_json": str(track_json) if track_json else None,
                       "meta": str(args.meta) if args.meta else None},
            "thresholds": asdict(thresholds),
        }

    text = json.dumps(_clean(report), ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
