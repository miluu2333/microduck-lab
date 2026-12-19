"""Unity track0 physics module for the MaixCAM Duck roller skate (mjlab).

This module ports the *original Unity scene* built by ``../../train_unity_track.py``
into the roller-skate training env.  It reuses the lap asset
``../../unity_track/unity_track0_lap.npz`` (1 cm road/height raster, 28 ordered
checkpoints, 49.4 m closed route, +154.8 mm / +-18.4 deg ramp) and adds, without
editing any existing file:

  * a collision height field (2 cm MuJoCo hfield with a small positive base
    thickness; the walkable surface follows the raster height),
  * the real ramp (it is part of ``height``; no separate box is invented),
  * per-segment and full-lap initial states,
  * signed cross-track deviation ("track offset", metres, left positive),
  * local progress (mileage along the route, laps, per-step advance),
  * fall / out-of-bounds tests relative to the *local terrain height*,
  * a speed/segment curriculum that climbs to the 2.0 m/s lap target,
  * ``apply_unity(cfg, ...)``, which patches a mjlab env config in place.

Design rules
------------
* Module import needs only numpy; torch is optional at import and mujoco/mjlab
  are imported inside the env layer, so ``test_unity.py`` Part A runs without a
  simulator.
* Truth pose is used for rewards, evaluation and (by default) the command slot.
  ``vision=True`` replaces the *observed* heading error with a camera estimate
  rendered from the same road raster, so the final visual control never reads
  the true pose.  Truth is kept for reward/eval only.
* No measured lap speed is claimed.  2.0 m/s is the training target; the speed
  profile is capped by local curvature, grade and ramp crest, and whether the
  average is reached is measured by the main controller, not here.

Integration (one call)::

    import unity
    cfg = unity.apply_unity(cfg, lap_path=None, vision=False)

``apply_unity`` mutates ``cfg`` (chain ``scene.spec_fn``, add startup/reset
events, terminations, commands and a reward) and returns it.  See README.md for
the exact contract and for the honest "not verified" list.
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

try:  # the geometry layer must stay importable without torch
    import torch
except Exception:  # pragma: no cover - only the env layer needs torch
    torch = None


HERE = Path(__file__).resolve().parent

LAP_FILENAME = "unity_track0_lap.npz"
LAP_DIRNAME = "unity_track"
LAP_ENV_VAR = "MICRODUCK_UNITY_LAP"


def _project_root(start: Path) -> Path:
    """rl_v1, whether this file stays in team/unity or is copied to the root."""
    for candidate in (start, start.parent, start.parent.parent):
        if (candidate / "course.json").is_file() or (candidate / "rewards.py").is_file():
            return candidate
    return start


def _asset_root(root: Path) -> Path:
    """Directory holding ``unity_track/unity_track0_lap.npz``.

    rl_v1 lives at ``maixcam_training/roller_track/rl_v1``, so the original Unity
    asset is TWO levels up (``maixcam_training``), not one (``roller_track``).
    The wrong level silently disabled the fallback asset and the camera detector.
    """
    candidates = []
    if len(root.parents) > 1:
        candidates.append(root.parents[1])
    candidates.extend(root.parents[:1])
    candidates.append(root)
    for candidate in candidates:
        if (candidate / LAP_DIRNAME / LAP_FILENAME).is_file():
            return candidate
    return root.parents[1] if len(root.parents) > 1 else root.parent


RL_V1 = _project_root(HERE)      # .../maixcam_training/roller_track/rl_v1
APP_ROOT = _asset_root(RL_V1)    # .../maixcam_training (holds unity_track/)

# ---------------------------------------------------------------- geometry ----
H_FIELD_GEOM = "unity_track0_height"
# MuJoCo hfield `size` is (x, y, elevation, base). `base` is the field's base
# thickness (a positive number), NOT a knob that raises the walkable surface, so
# it stays small and is never used to shift the ground. `elevation` is the raster
# height span, recomputed from the asset in add_track(). check_surface() then
# measures the compiled terrain, so a convention surprise shows up as a number.
H_FIELD_BASE = 0.004         # m, positive base thickness of the height field
H_FIELD_ELEVATION = 0.154    # m, default raster height span (overridden per asset)
H_FIELD_SURFACE_TOL = 0.010  # m, accepted |measured - raster| before reporting bad
COLLISION_STRIDE = 2         # 1 cm source raster -> 2 cm collision grid
ROAD_TEXTURE_RGB = ((239, 239, 239), (42, 45, 65))   # road, off-road
TRACK_FRICTION = (0.3, 0.005, 0.0001)

# ------------------------------------------------------------- running rules ---
FRICTION = (0.22, 0.45)      # measured-plausible PLA/road range from the track README
FALL_Z = 0.075               # trunk height above the LOCAL surface -> fallen
FALL_UP = 0.5                # trunk-up . world-up -> fallen
STAND_Z = 0.1335             # roller trunk height above the local surface
STAND_Z_JITTER = (0.0, 0.010)
SPAWN_OFFSET = (-0.03, 0.03)  # metres, lateral, teaches recovery from an offset
SPAWN_YAW = 0.10             # radians
MAX_SPEED = 2.4              # m/s, hard profile cap
TARGET_LAP_SPEED = 2.0       # m/s average lap training target
A_LAT_MAX = 3.0              # m/s^2, ~mu*g at mu=0.30
V_UPHILL = 1.1
V_DOWNHILL = 2.2
V_CREST = 1.2
GRADE_THRESH = 0.06
V_MIN = 0.25                 # curriculum target floor only; the geometric
                             # profile may be lower at a razor-tight corner
PREVIEW_M = 0.6              # look-ahead that turns cross-track into a heading
BRAKE_MPS2 = 1.2             # speed-profile look-ahead deceleration
LOOKAHEAD_M = 0.8
PROJECT_WINDOW = 15          # route points (1 cm each) searched around the hint
OFF_TRACK_GRACE_STEPS = 5
ROAD_DILATE_CELLS = 3        # 3 cm tolerance on the visible-lane raster
DRIVE_RANGE = 0.6            # obs[48] contract: drive in [0, 0.6]
RAMP_GRADE = 0.12            # segment label threshold (~6.8 deg)
ARC_KAPPA = 0.5              # segment label threshold (R < 2 m)
SEGMENT_LABELS = ("flat", "arc_left", "arc_right", "ramp_up", "ramp_down")
FULL_STEPS = 4_000_000       # env steps from the first to the final curriculum stage

# (stage, start fraction of the schedule, speed ceiling m/s)
CURRICULUM = (
    ("flat", 0.00, 0.9),
    ("arcs", 0.20, 1.3),
    ("ramp", 0.40, 1.6),
    ("lap", 0.60, 1.9),
    ("fast", 0.80, 2.1),
)
CURRICULUM_ALLOW_RAMP = {"flat": False, "arcs": False, "ramp": True, "lap": True, "fast": True}
CURRICULUM_FULL_LAP = {"flat": False, "arcs": False, "ramp": False, "lap": True, "fast": True}

VISION_HZ = 25               # one camera frame every second control step
VISION_LOST_LIMIT = 3
VISION_SMOOTH = 0.6
CAMERA_HEIGHT = 0.18
CAMERA_PITCH_DEG = 14.0
CAMERA_HFOV_DEG = 68.0
CAMERA_WIDTH = 160
CAMERA_HEIGHT_PX = 120

__all__ = [
    "TrackLap", "Segment", "Curriculum", "UnityTrackState", "TrackBatch",
    "load_lap", "find_lap_path", "curriculum", "spawn_plan", "height_at",
    "fall_mask", "render_road_image", "camera_error", "apply_unity",
    "vision_gate", "observed_heading", "check_surface", "wheel_geom_ids",
    "setup_unity", "reset_unity", "force_spawn", "clear_forced_spawn",
    "unity_fallen", "unity_off_track",
    "unity_reward", "describe_unity", "command_classes",
]


# ------------------------------------------------------------------- paths ----
def _path_variants(value):
    """A path as given plus its resolution against the project roots."""
    given = Path(value).expanduser()
    out = [given]
    if not given.is_absolute():
        for base in (RL_V1, APP_ROOT, HERE):
            candidate = base / given
            if candidate not in out:
                out.append(candidate)
    return out


def lap_candidates():
    """Default places the lap asset may live, most specific first.

    A relative ``MICRODUCK_UNITY_LAP`` (the handoff uses
    ``../../unity_track/unity_track0_lap.npz``) is resolved by
    ``find_lap_path`` against the working directory, rl_v1, the asset root and
    this module's directory, so the same value works from ``rl_v1`` and from
    ``team/unity``.
    """
    out = (
        RL_V1 / LAP_DIRNAME / LAP_FILENAME,      # required by TASK: ../../unity_track/...
        APP_ROOT / LAP_DIRNAME / LAP_FILENAME,   # the original Unity track source
        HERE / LAP_FILENAME,                     # a local copy next to this module
    )
    seen, unique = set(), []
    for candidate in out:
        key = str(candidate)
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def find_lap_path(explicit=None) -> Path:
    """Resolve the lap asset; an explicitly requested file must exist.

    ``explicit`` (argument or ``MICRODUCK_UNITY_LAP``) is never silently replaced
    by a fallback: a wrong path raises instead of training on another track.
    """
    requested = []
    if explicit is not None:
        requested = _path_variants(explicit)
    elif os.environ.get(LAP_ENV_VAR):
        requested = _path_variants(os.environ[LAP_ENV_VAR])
    for candidate in requested:
        if candidate.is_file():
            return candidate.resolve()
    if requested:
        raise FileNotFoundError(
            "requested Unity lap asset not found. Looked for:\n  "
            + "\n  ".join(str(candidate) for candidate in requested))
    defaults = lap_candidates()
    for candidate in defaults:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Unity lap asset not found. Looked for:\n  "
        + "\n  ".join(str(candidate) for candidate in defaults)
        + f"\nSet {LAP_ENV_VAR} or pass lap_path=.")


# ------------------------------------------------------------------ geometry --
def _wrap_pi(values):
    return (values + math.pi) % (2.0 * math.pi) - math.pi


def _dilate(mask: np.ndarray, iterations: int) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    for _ in range(int(iterations)):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        out = (padded[1:-1, 1:-1] | padded[:-2, 1:-1] | padded[2:, 1:-1]
               | padded[1:-1, :-2] | padded[1:-1, 2:])
    return out


def _as_1d(value):
    return np.atleast_1d(np.asarray(value))


def _bilinear(raster: np.ndarray, origin, step: float, x, y):
    """Bilinear sample of a [row=y, col=x] raster; also returns an inside mask."""
    x = _as_1d(x).astype(np.float64)
    y = _as_1d(y).astype(np.float64)
    ny, nx = raster.shape
    fx = (x - float(origin[0])) / step
    fy = (y - float(origin[1])) / step
    inside = (fx >= 0.0) & (fy >= 0.0) & (fx <= nx - 1) & (fy <= ny - 1)
    fx = np.clip(fx, 0.0, nx - 1)
    fy = np.clip(fy, 0.0, ny - 1)
    i0 = np.minimum(np.floor(fx).astype(np.int64), nx - 2)
    j0 = np.minimum(np.floor(fy).astype(np.int64), ny - 2)
    wx = fx - i0
    wy = fy - j0
    a = raster[j0, i0]
    b = raster[j0, i0 + 1]
    c = raster[j0 + 1, i0]
    d = raster[j0 + 1, i0 + 1]
    value = (1.0 - wy) * ((1.0 - wx) * a + wx * b) + wy * ((1.0 - wx) * c + wx * d)
    return np.asarray(value, dtype=np.float64), inside


def height_at(lap: "TrackLap", x, y):
    """Terrain surface height (m) under ``(x, y)`` plus an inside-track mask."""
    return _bilinear(lap.height, lap.origin, lap.step, x, y)


class Projection(NamedTuple):
    index: int          # nearest route point
    offset: float       # signed cross-track error, m, left positive
    mileage: float      # arc length along the lap, m, in [0, lap_length)
    along: float        # residual along the tangent, m
    distance: float     # planar distance to the route, m


@dataclass
class Segment:
    """One checkpoint-to-checkpoint piece of the lap."""

    index: int
    start: int
    end: int
    label: str
    length: float
    mean_grade: float
    max_grade: float
    mean_kappa: float
    min_speed: float

    def as_dict(self):
        return dict(index=self.index, start=int(self.start), end=int(self.end),
                    label=self.label, length=round(self.length, 4),
                    mean_grade=round(self.mean_grade, 4),
                    max_grade=round(self.max_grade, 4),
                    mean_kappa=round(self.mean_kappa, 4),
                    min_speed=round(self.min_speed, 4))


@dataclass
class TrackLap:
    """The Unity lap0 asset plus everything derived from it once at load time."""

    path: str
    road: np.ndarray            # bool [ny, nx] visible lane
    height: np.ndarray          # float32 [ny, nx] terrain surface, m
    origin: np.ndarray          # float64 [2] (x0, y0) of cell (0, 0)
    step: float                 # m per raster cell (0.01)
    route: np.ndarray           # float64 [P, 3] ordered, closed by wrap
    checkpoint_indices: np.ndarray   # int64 [K] route index of each checkpoint
    lap_length: float           # m, closed
    ds: np.ndarray              # float64 [P] step length to the next point
    s: np.ndarray               # float64 [P] arc length from route[0]
    tangent: np.ndarray         # float64 [P, 2] unit tangent
    yaw_ref: np.ndarray         # float64 [P] route heading, rad, left positive
    kappa: np.ndarray           # float64 [P] signed curvature, 1/m, left positive
    grade: np.ndarray           # float64 [P] dz / ds (tan of the pitch)
    speed_limit: np.ndarray     # float64 [P] geometric profile cap, m/s
    labels: np.ndarray          # int64 [P] index into SEGMENT_LABELS
    segments: list              # list[Segment]
    drivable: np.ndarray        # bool [ny, nx] visible lane dilated by 3 cm
    route_clearance: float      # m, min distance from the route cell to off-road

    # -- raster access -----------------------------------------------------
    @property
    def shape(self):
        return self.road.shape

    @property
    def extent(self):
        ny, nx = self.road.shape
        return np.array([(nx - 1) * self.step, (ny - 1) * self.step])

    @property
    def center(self):
        return self.origin + 0.5 * self.extent

    def height_at(self, x, y):
        return _bilinear(self.height, self.origin, self.step, x, y)

    def road_at(self, x, y):
        ny, nx = self.road.shape
        ix = np.rint((_as_1d(x) - self.origin[0]) / self.step).astype(np.int64)
        iy = np.rint((_as_1d(y) - self.origin[1]) / self.step).astype(np.int64)
        inside = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny)
        value = self.road[np.clip(iy, 0, ny - 1), np.clip(ix, 0, nx - 1)]
        return value & inside

    def on_track(self, x, y):
        """True where the robot is still on the (dilated) visible lane."""
        ny, nx = self.road.shape
        ix = np.rint((_as_1d(x) - self.origin[0]) / self.step).astype(np.int64)
        iy = np.rint((_as_1d(y) - self.origin[1]) / self.step).astype(np.int64)
        inside = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny)
        value = self.drivable[np.clip(iy, 0, ny - 1), np.clip(ix, 0, nx - 1)]
        return value & inside

    def segment_at(self, index: int) -> Segment:
        """Segment that owns a route index (wrap-aware)."""
        idx = int(index) % len(self.labels)
        for segment in self.segments:
            start, end = int(segment.start), int(segment.end)
            if start <= end:
                if start <= idx < end:
                    return segment
            elif idx >= start or idx < end:
                return segment
        return self.segments[0]

    # -- projection --------------------------------------------------------
    def project(self, x: float, y: float, hint: int | None = None,
                window: int = PROJECT_WINDOW) -> Projection:
        """Nearest route point, signed cross-track and mileage for one pose."""
        point = np.array([float(x), float(y)], dtype=np.float64)
        if hint is None:
            candidates = np.arange(len(self.route))
        else:
            span = np.arange(-int(window), int(window) + 1)
            candidates = (int(hint) + span) % len(self.route)
        delta = self.route[candidates, :2] - point
        distance = np.linalg.norm(delta, axis=1)
        best = int(np.argmin(distance))
        index = int(candidates[best])
        tangent = self.tangent[index]
        residual = point - self.route[index, :2]
        offset = float(tangent[0] * residual[1] - tangent[1] * residual[0])
        along = float(tangent @ residual)
        mileage = float((self.s[index] + along) % self.lap_length)
        return Projection(index, offset, mileage, along, float(distance[best]))

    # -- reporting ---------------------------------------------------------
    def describe(self) -> dict:
        labels = {}
        for segment in self.segments:
            labels[segment.label] = labels.get(segment.label, 0) + 1
        return dict(
            path=self.path, raster_shape=list(self.road.shape), step_m=self.step,
            origin=[float(v) for v in self.origin],
            route_points=int(len(self.route)), checkpoints=int(len(self.checkpoint_indices)),
            lap_length_m=round(self.lap_length, 4),
            ramp_height_m=round(float(self.height.max() - self.height.min()), 4),
            max_up_deg=round(float(np.rad2deg(np.arctan(self.grade.max()))), 3),
            max_down_deg=round(float(np.rad2deg(np.arctan(-self.grade.min()))), 3),
            max_abs_kappa=round(float(np.abs(self.kappa).max()), 4),
            min_clearance_m=round(float(self.route_clearance), 4),
            speed_limit_min=round(float(self.speed_limit.min()), 3),
            speed_limit_median=round(float(np.median(self.speed_limit)), 3),
            speed_limit_max=round(float(self.speed_limit.max()), 3),
            segments={k: labels.get(k, 0) for k in SEGMENT_LABELS},
        )


def _route_geometry(route: np.ndarray, smoothing: int = 3):
    """ds, arc length, tangent, heading, curvature, grade for a closed route."""
    route = np.asarray(route, dtype=np.float64)
    count = len(route)
    step = np.roll(route, -1, axis=0) - route
    ds = np.linalg.norm(step[:, :2], axis=1)
    ds = np.maximum(ds, 1e-6)
    s = np.concatenate(([0.0], np.cumsum(ds)[:-1]))
    length = float(ds.sum())

    index = np.arange(count)
    before = (index - smoothing) % count
    after = (index + smoothing) % count
    direction = route[after, :2] - route[before, :2]
    norm = np.linalg.norm(direction, axis=1)
    norm = np.where(norm < 1e-9, 1.0, norm)
    tangent = direction / norm[:, None]
    yaw = np.arctan2(tangent[:, 1], tangent[:, 0])

    arc = (s[after] - s[before]) % length
    arc = np.where(arc < 1e-6, 1e-3, arc)
    kappa = _wrap_pi(yaw[after] - yaw[before]) / arc
    grade = (route[after, 2] - route[before, 2]) / arc
    return ds, s, length, tangent, yaw, kappa, grade


def _speed_profile(kappa, grade, spacing, max_speed=MAX_SPEED):
    """Curvature/grade/crest cap, then a braking look-ahead along the lap.

    No artificial floor here: where the curvature cap is below ``V_MIN`` the
    profile has to say so (the reference speed is a hard geometric limit).  V_MIN
    is only a floor for the curriculum target in ``spawn_plan``.
    """
    curve = np.sqrt(A_LAT_MAX / np.maximum(np.abs(kappa), 1e-3))
    limit = np.minimum(curve, max_speed)
    limit = np.where(grade > GRADE_THRESH, np.minimum(limit, V_UPHILL), limit)
    limit = np.where(grade < -GRADE_THRESH, np.minimum(limit, V_DOWNHILL), limit)

    count = len(grade)
    wide_before = grade[(np.arange(count) - 10) % count]
    wide_after = grade[(np.arange(count) + 10) % count]
    transition = (np.sign(wide_before) != np.sign(wide_after)) & (
        np.maximum(np.abs(wide_before), np.abs(wide_after)) > GRADE_THRESH)
    limit = np.where(transition, np.minimum(limit, V_CREST), limit)

    limit = np.clip(limit, 0.0, max_speed)
    reach = max(int(round(LOOKAHEAD_M / max(float(spacing), 1e-3))), 1)
    out = limit.copy()
    for ahead in range(1, reach + 1):
        distance = ahead * float(spacing)
        cap = np.sqrt(np.roll(limit, -ahead) ** 2 + 2.0 * BRAKE_MPS2 * distance)
        out = np.minimum(out, cap)
    return np.clip(out, 0.0, max_speed)


def _build_segments(route, checkpoint, s, length, kappa, grade, speed_limit):
    count = len(route)
    segments = []
    labels = np.zeros(count, dtype=np.int64)
    for number, start in enumerate(checkpoint.tolist()):
        end = int(checkpoint[(number + 1) % len(checkpoint)])
        if end <= start:
            end += count
        idx = np.arange(int(start), int(end)) % count
        if len(idx) == 0:
            idx = np.array([int(start)])
        grade_seg = grade[idx]
        kappa_seg = kappa[idx]
        max_abs_grade = float(np.abs(grade_seg).max())
        mean_grade = float(grade_seg.mean())
        mean_kappa = float(kappa_seg.mean())
        if max_abs_grade >= RAMP_GRADE:
            label = "ramp_up" if mean_grade > 0.0 else "ramp_down"
        elif abs(mean_kappa) >= ARC_KAPPA:
            label = "arc_left" if mean_kappa > 0.0 else "arc_right"
        else:
            label = "flat"
        segments.append(Segment(
            index=number, start=int(start), end=int(end), label=label,
            length=float((s[idx[-1]] - s[idx[0]]) % length),
            mean_grade=mean_grade, max_grade=max_abs_grade,
            mean_kappa=mean_kappa, min_speed=float(speed_limit[idx].min())))
        labels[idx] = SEGMENT_LABELS.index(label)
    return segments, labels


def _load_lap(path: Path) -> TrackLap:
    with np.load(path) as source:
        required = ("road", "height", "origin", "step", "route", "checkpoint_indices")
        missing = [key for key in required if key not in source.files]
        if missing:
            raise ValueError(
                f"{path} is not the Unity lap asset: missing {missing}; "
                f"found {sorted(source.files)}")
        road = np.asarray(source["road"], dtype=bool)
        height = np.asarray(source["height"], dtype=np.float32)
        origin = np.asarray(source["origin"], dtype=np.float64).reshape(2)
        step = float(np.asarray(source["step"]).reshape(-1)[0])
        route = np.asarray(source["route"], dtype=np.float64)
        checkpoint = np.asarray(source["checkpoint_indices"], dtype=np.int64).ravel()

    if road.shape != height.shape:
        raise ValueError(f"road/height shape mismatch: {road.shape} vs {height.shape}")
    if route.ndim != 2 or route.shape[1] != 3 or len(route) < 16:
        raise ValueError(f"route must be [P>=16, 3], got {route.shape}")
    if not (0.0 < step < 0.5):
        raise ValueError(f"implausible raster step {step}")
    if np.any(np.diff(checkpoint) <= 0) or checkpoint[0] < 0 or checkpoint[-1] >= len(route):
        raise ValueError(f"checkpoint indices must increase inside the route: {checkpoint}")

    ds, s, length, tangent, yaw, kappa, grade = _route_geometry(route)
    spacing = float(np.median(ds))
    speed_limit = _speed_profile(kappa, grade, spacing)
    segments, labels = _build_segments(route, checkpoint, s, length, kappa, grade,
                                       speed_limit)
    drivable = _dilate(road, ROAD_DILATE_CELLS)

    ix = np.clip(np.rint((route[:, 0] - origin[0]) / step).astype(np.int64),
                 0, road.shape[1] - 1)
    iy = np.clip(np.rint((route[:, 1] - origin[1]) / step).astype(np.int64),
                 0, road.shape[0] - 1)
    on_lane = road[iy, ix]
    if not on_lane.all():
        bad = int((~on_lane).sum())
        raise ValueError(
            f"{bad}/{len(route)} route points leave the visible-lane raster; "
            "the lap asset and this module disagree about the coordinate frame")

    lap = TrackLap(
        path=str(path), road=road, height=height, origin=origin, step=step,
        route=route, checkpoint_indices=checkpoint, lap_length=length, ds=ds, s=s,
        tangent=tangent, yaw_ref=yaw, kappa=kappa, grade=grade, speed_limit=speed_limit,
        labels=labels, segments=segments, drivable=drivable, route_clearance=0.0)
    lap.route_clearance = _route_clearance(lap)
    return lap


def _route_clearance(lap: TrackLap, reach: int = 30) -> float:
    """Smallest Chebyshev distance from a route cell to a non-road cell (m)."""
    road = lap.road
    ny, nx = road.shape
    ix = np.clip(np.rint((lap.route[:, 0] - lap.origin[0]) / lap.step).astype(np.int64),
                 0, nx - 1)
    iy = np.clip(np.rint((lap.route[:, 1] - lap.origin[1]) / lap.step).astype(np.int64),
                 0, ny - 1)
    best = np.full(len(ix), np.inf)
    for distance in range(0, int(reach) + 1):
        if distance == 0:
            hit = ~road[iy, ix]
        else:
            hit = np.zeros(len(ix), dtype=bool)
            for dy in range(-distance, distance + 1):
                for dx in (-distance, distance):
                    hit |= ~road[np.clip(iy + dy, 0, ny - 1), np.clip(ix + dx, 0, nx - 1)]
            for dx in range(-distance + 1, distance):
                for dy in (-distance, distance):
                    hit |= ~road[np.clip(iy + dy, 0, ny - 1), np.clip(ix + dx, 0, nx - 1)]
        fresh = hit & ~np.isfinite(best)
        best[fresh] = distance * lap.step
        if np.all(np.isfinite(best)):
            break
    finite = best[np.isfinite(best)]
    return float(finite.min()) if finite.size else float("inf")


_lap_cache: dict[str, TrackLap] = {}


def load_lap(path=None, *, use_cache: bool = True) -> TrackLap:
    """Load and validate the lap once; the env reuses the same arrays."""
    resolved = find_lap_path(path)
    key = str(resolved)
    if use_cache and key in _lap_cache:
        return _lap_cache[key]
    lap = _load_lap(resolved)
    if use_cache:
        _lap_cache[key] = lap
    return lap


get_lap = load_lap


# --------------------------------------------------------------- curriculum ---
@dataclass(frozen=True)
class Curriculum:
    stage: str
    progress: float          # 0..1 along the full schedule
    ceiling: float           # m/s, interpolated speed ceiling
    full_lap: bool
    allowed_labels: tuple

    def as_dict(self):
        return dict(stage=self.stage, progress=round(self.progress, 4),
                    ceiling=round(self.ceiling, 4), full_lap=self.full_lap,
                    allowed_labels=list(self.allowed_labels))


def curriculum(step, full_steps: float = FULL_STEPS, max_speed: float = MAX_SPEED) -> Curriculum:
    """Deterministic stage + speed ceiling from the global env-step counter."""
    progress = 0.0 if full_steps <= 0 else float(step) / float(full_steps)
    progress = min(max(progress, 0.0), 1.0)
    stage = CURRICULUM[0][0]
    for name, start, _ceiling in CURRICULUM:
        if progress + 1e-12 >= start:
            stage = name
    stages = [entry for entry in CURRICULUM]
    current = stages[0]
    following = stages[-1]
    for number, entry in enumerate(stages):
        if progress + 1e-12 >= entry[1]:
            current = entry
            following = stages[min(number + 1, len(stages) - 1)]
    span = max(following[1] - current[1], 1e-9)
    blend = min(max((progress - current[1]) / span, 0.0), 1.0)
    ceiling = current[2] + (following[2] - current[2]) * blend
    ceiling = min(ceiling, max_speed)
    allowed = tuple(label for label in SEGMENT_LABELS
                    if CURRICULUM_ALLOW_RAMP[stage] or not label.startswith("ramp"))
    return Curriculum(stage=stage, progress=progress, ceiling=ceiling,
                      full_lap=CURRICULUM_FULL_LAP[stage], allowed_labels=allowed)


def _hash01(value: float) -> float:
    return ((int(value) * 2654435761 + 1013904223) % 4294967296) / 4294967296.0


def _sample_pool(lap: TrackLap, allowed_labels, include_ramp: bool):
    pool = [segment for segment in lap.segments if segment.label in allowed_labels]
    if not include_ramp:
        pool = [segment for segment in pool if not segment.label.startswith("ramp")]
    if not pool:
        pool = list(lap.segments)
    return pool


def spawn_plan(lap: TrackLap, state: Curriculum, count: int, epoch: int,
               max_speed: float = MAX_SPEED):
    """Deterministic segment/lap spawn indices and per-episode speed targets.

    Cycling through the allowed segments (and through all 28 checkpoints for the
    full-lap stages) guarantees coverage; a counter hash supplies the phase, so
    the same ``epoch`` always reproduces the same plan.
    """
    if count <= 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    pool = _sample_pool(lap, state.allowed_labels, state.full_lap or "ramp" in state.stage)
    indices = np.zeros(int(count), dtype=np.int64)
    targets = np.zeros(int(count), dtype=np.float64)
    for i in range(int(count)):
        slot = int(epoch) * int(count) + i
        segment = pool[slot % len(pool)]
        span = max(int(segment.end) - int(segment.start), 1)
        phase = 0.12 + 0.76 * _hash01(slot * 7 + 3)
        indices[i] = (int(segment.start) + int(phase * span)) % len(lap.route)
        target = state.ceiling * (0.85 + 0.15 * _hash01(slot * 13 + 5))
        targets[i] = min(max(float(target), V_MIN), float(max_speed))
    return indices, targets


# --------------------------------------------------------------------- vision --
@lru_cache(maxsize=1)
def _detector():
    """The board's wide-road detector, loaded from the Unity asset directory."""
    for directory in (RL_V1 / LAP_DIRNAME, APP_ROOT / LAP_DIRNAME):
        source = directory / "wide_track_vision.py"
        if not source.is_file():
            continue
        spec = importlib.util.spec_from_file_location("unity_wide_track_vision", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.detect_wide_road
    return None


def render_road_image(lap: TrackLap, x: float, y: float, surface_z: float, yaw: float,
                      *, pitch_deg: float = CAMERA_PITCH_DEG,
                      hfov_deg: float = CAMERA_HFOV_DEG,
                      width: int = CAMERA_WIDTH, height: int = CAMERA_HEIGHT_PX,
                      camera_height: float = CAMERA_HEIGHT):
    """Render the Unity lane from an ideal stabilised pinhole camera.

    Same geometry-only projection as ``unity_track/evaluate_track_camera.py``:
    rays are marched through the height raster and a pixel is ``road`` when the
    first hit is inside the visible lane.  Returns a packed uint8 grayscale image.
    """
    theta = math.radians(pitch_deg)
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    side = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    vertical = np.array([0.0, 0.0, 1.0])
    optical = forward * math.cos(theta) - vertical * math.sin(theta)
    up = forward * math.sin(theta) + vertical * math.cos(theta)
    focal = width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    px, py = np.meshgrid(np.arange(width), np.arange(height))
    ray = (optical
           + (px[..., None] - (width - 1) / 2.0) / focal * side
           - (py[..., None] - (height - 1) / 2.0) / focal * up)
    origin = np.array([x, y, surface_z + camera_height])
    mask = np.zeros((height, width), dtype=bool)
    pending = np.ones_like(mask)
    raster = lap.height
    road = lap.road
    ny, nx = raster.shape
    for distance in np.arange(0.09, 1.62, 0.02):
        position = origin + ray * distance
        i = np.rint((position[..., 0] - lap.origin[0]) / lap.step).astype(np.int64)
        j = np.rint((position[..., 1] - lap.origin[1]) / lap.step).astype(np.int64)
        valid = (i >= 0) & (j >= 0) & (i < nx) & (j < ny)
        i = np.clip(i, 0, nx - 1)
        j = np.clip(j, 0, ny - 1)
        hit = pending & (position[..., 2] <= raster[j, i])
        mask |= hit & valid & road[j, i]
        pending &= ~hit
        if not pending.any():
            break
    return np.where(mask, np.uint8(235), np.uint8(25)).astype(np.uint8).ravel()


def camera_error(error_px: float, width: int = CAMERA_WIDTH,
                 hfov_deg: float = CAMERA_HFOV_DEG) -> float:
    """Pixel offset of the lane centre -> heading error (rad), left positive.

    The lane is right of the image centre when the robot sits left of it, so the
    sign is flipped: a positive pixel error steers right (negative heading error).
    """
    focal = width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    return -math.atan2(float(error_px), focal)


def vision_frame(lap: TrackLap, x: float, y: float, surface_z: float, yaw: float):
    """(error_px, heading_error_rad) for one camera frame, or (None, None)."""
    detect = _detector()
    if detect is None:
        return None, None
    frame = render_road_image(lap, x, y, surface_z, yaw)
    reading = detect(frame.tobytes(), CAMERA_WIDTH, CAMERA_HEIGHT_PX)
    if reading is None:
        return None, None
    return float(reading.error_px), camera_error(reading.error_px)


# ------------------------------------------------------------------- torch ----
def _require_torch():
    if torch is None:
        raise RuntimeError("torch is required for the mjlab env layer of unity.py")
    return torch


def _torch_bilinear(height, origin, step, xy):
    """Bilinear surface height for [N, 2] track-local xy; returns (h, inside)."""
    t = _require_torch()
    ny, nx = height.shape
    fx = (xy[:, 0] - origin[0]) / step
    fy = (xy[:, 1] - origin[1]) / step
    inside = (fx >= 0) & (fy >= 0) & (fx <= nx - 1) & (fy <= ny - 1)
    fx = fx.clamp(0.0, nx - 1)
    fy = fy.clamp(0.0, ny - 1)
    i0 = fx.floor().long().clamp(0, nx - 2)
    j0 = fy.floor().long().clamp(0, ny - 2)
    wx = fx - i0.to(fx.dtype)
    wy = fy - j0.to(fy.dtype)
    flat = height.reshape(-1)
    a = flat[j0 * nx + i0]
    b = flat[j0 * nx + i0 + 1]
    c = flat[(j0 + 1) * nx + i0]
    d = flat[(j0 + 1) * nx + i0 + 1]
    value = (1.0 - wy) * ((1.0 - wx) * a + wx * b) + wy * ((1.0 - wx) * c + wx * d)
    return value, inside


def fall_mask(z_relative, up, fall_z: float = FALL_Z, fall_up: float = FALL_UP):
    """Fallen when the trunk is low above the LOCAL surface, tipped, or NaN."""
    if torch is not None and torch.is_tensor(z_relative):
        finite = torch.isfinite(z_relative) & torch.isfinite(up)
        return (z_relative < fall_z) | (up < fall_up) | ~finite
    z = np.asarray(z_relative, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    return (z < fall_z) | (u < fall_up) | ~np.isfinite(z) | ~np.isfinite(u)


def vision_gate(estimate, lost, lost_limit: int = VISION_LOST_LIMIT):
    """Mask a camera estimate; lost frames yield zero, never the true error."""
    if torch is not None and torch.is_tensor(estimate):
        counter = torch.as_tensor(lost, device=estimate.device)
        dead = counter >= int(lost_limit)
        return torch.where(dead, torch.zeros_like(estimate), estimate), ~dead
    estimate = np.asarray(estimate, dtype=np.float64)
    dead = np.asarray(lost) >= int(lost_limit)
    return np.where(dead, 0.0, estimate), ~dead


def observed_heading(truth_error, estimate=None, lost=None, *, vision: bool = False,
                     lost_limit: int = VISION_LOST_LIMIT):
    """The heading error allowed into ``obs[50]``.

    Truth is only returned when the visual stage is off.  With ``vision=True``
    the only inputs are the camera estimate and the lost-frame counter, so this
    function cannot leak the true pose error even when the detector dies or no
    frame has arrived yet.
    """
    if not vision:
        return truth_error
    if estimate is None or lost is None:
        raise ValueError("vision=True needs a camera estimate and a lost counter")
    gated, _alive = vision_gate(estimate, lost, lost_limit)
    return gated


def _quat_yaw_pitch(yaw, pitch):
    """wxyz quaternion for Rz(yaw) * Ry(pitch), same order as the track module."""
    t = _require_torch()
    try:
        from mjlab.utils.lab_api.math import quat_from_euler_xyz

        zero = torch.zeros_like(yaw)
        return quat_from_euler_xyz(zero, pitch, yaw)
    except Exception:  # pragma: no cover - fallback when mjlab moves the helper
        half_y, half_p = yaw * 0.5, pitch * 0.5
        cy, sy = torch.cos(half_y), torch.sin(half_y)
        cp, sp = torch.cos(half_p), torch.sin(half_p)
        return t.stack((cy * cp, -sy * sp, cy * sp, cp * sy), dim=-1)


def _wrap_angle(value):
    t = _require_torch()
    return t.atan2(t.sin(value), t.cos(value))


# -------------------------------------------------------------- track state ---
class UnityTrackState:
    """Per-environment Unity-track bookkeeping shared by command/reward/events."""

    def __init__(self, lap: TrackLap, env, *, fall_z: float = FALL_Z,
                 fall_up: float = FALL_UP, max_speed: float = MAX_SPEED,
                 target_speed: float = TARGET_LAP_SPEED, full_steps: float = FULL_STEPS,
                 vision: bool = False, preview: float = PREVIEW_M,
                 window: int = PROJECT_WINDOW, play: bool = False):
        t = _require_torch()
        self.lap = lap
        self.play = bool(play)
        self.vision = bool(vision)
        self.preview = float(preview)
        self.window = int(window)
        self.fall_z = float(fall_z)
        self.fall_up = float(fall_up)
        self.max_speed = float(max_speed)
        self.target_speed_default = float(target_speed)
        self.full_steps = float(full_steps)
        self.device = getattr(env, "device", None) or t.device("cpu")
        self.dt = float(env.step_dt)

        origins = getattr(env.scene, "env_origins", None)
        if origins is None:
            terrain = getattr(env.scene, "terrain", None)
            origins = getattr(terrain, "env_origins", None)
        if origins is None:
            origins = t.zeros((env.num_envs, 3), device=self.device)
        origins = t.as_tensor(origins, device=self.device)
        self.origin_xy = origins[:, :2].to(dtype=t.float32)

        f32 = dict(dtype=t.float32, device=self.device)
        self.route = t.as_tensor(lap.route, **f32)
        self.tangent = t.as_tensor(lap.tangent, **f32)
        self.yaw_ref = t.as_tensor(lap.yaw_ref, **f32)
        self.kappa = t.as_tensor(lap.kappa, **f32)
        self.grade = t.as_tensor(lap.grade, **f32)
        self.speed_limit = t.as_tensor(lap.speed_limit, **f32)
        self.labels = t.as_tensor(lap.labels, device=self.device)
        self.s_table = t.as_tensor(lap.s, **f32)
        self.height = t.as_tensor(lap.height, **f32)
        self.height_shape = tuple(lap.height.shape)
        self.drivable = t.as_tensor(lap.drivable, device=self.device)
        self.checkpoint = t.as_tensor(lap.checkpoint_indices, device=self.device)
        self.length = float(lap.lap_length)
        self.step = float(lap.step)
        self.origin = t.as_tensor(lap.origin, **f32)
        self.preview_t = float(self.preview)

        count = int(env.num_envs)
        long = dict(dtype=t.long, device=self.device)
        self.n = count
        self.idx = t.zeros(count, **long)
        self.hint = t.zeros(count, **long)
        self.spawn = t.zeros(count, **long)
        self.segment = t.zeros(count, **long)
        self.mileage = t.zeros(count, **f32)
        self.s = t.zeros(count, **f32)
        self.offset = t.zeros(count, **f32)
        self.speed = t.zeros(count, **f32)
        self.step_distance = t.zeros(count, **f32)
        self.progress = t.zeros(count, **f32)
        self.lap_count = t.zeros(count, **long)
        self.target = t.zeros(count, **f32)
        self.needs_project = t.ones(count, dtype=t.bool, device=self.device)
        self.fresh = t.ones(count, dtype=t.bool, device=self.device)
        self.vision_est = t.zeros(count, **f32)
        self.lost = t.zeros(count, **long)
        self.epoch = 0
        self.steps = 0
        self.forced_spawn = None
        self.forced_target = None
        self.curve = self._current_curriculum(env)
        self.window_t = t.arange(-self.window, self.window + 1, device=self.device)

    # -- helpers -----------------------------------------------------------
    def _current_curriculum(self, env) -> Curriculum:
        if self.play:
            return curriculum(self.full_steps, self.full_steps, self.max_speed)
        step = float(getattr(env, "common_step_counter", 0))
        return curriculum(step, self.full_steps, self.max_speed)

    def refresh_curriculum(self, env) -> None:
        self.curve = self._current_curriculum(env)

    def surface_height(self, xy):
        """Track-local [N, 2] xy -> (surface z, inside-track mask)."""
        return _torch_bilinear(self.height, self.origin, self.step, xy)

    def on_track(self, xy):
        t = _require_torch()
        ny, nx = self.height_shape
        ix = ((xy[:, 0] - self.origin[0]) / self.step).round().long()
        iy = ((xy[:, 1] - self.origin[1]) / self.step).round().long()
        inside = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny)
        value = self.drivable[iy.clamp(0, ny - 1), ix.clamp(0, nx - 1)]
        return value & inside

    # -- per-step projection ----------------------------------------------
    def update(self, env) -> None:
        """Update nearest route index, cross-track, mileage and speed."""
        t = _require_torch()
        robot = env.scene["robot"]
        position = robot.data.root_link_pos_w
        xy = position[:, :2].to(dtype=t.float32) - self.origin_xy
        route_xy = self.route[:, :2]
        fresh = self.needs_project

        if bool(fresh.any()):
            distance = (route_xy[None, :, :] - xy[:, None, :]).square().sum(-1)
            global_idx = distance.argmin(dim=1)
            base = t.where(fresh, global_idx, self.hint)
        else:
            base = self.hint

        window = (base[:, None] + self.window_t[None, :]) % route_xy.shape[0]
        distance = (route_xy[window] - xy[:, None, :]).square().sum(-1)
        best = distance.argmin(dim=1, keepdim=True)
        idx = window.gather(1, best).squeeze(1)

        residual = xy - route_xy[idx]
        tangent = self.tangent[idx]
        offset = tangent[:, 0] * residual[:, 1] - tangent[:, 1] * residual[:, 0]
        along = (tangent * residual).sum(-1)
        s_new = t.remainder(self.s_table[idx] + along, self.length)

        delta = s_new - self.s
        delta = delta - self.length * t.round(delta / self.length)
        self.mileage = t.where(fresh, s_new, self.mileage + delta)
        self.step_distance = t.where(fresh, t.zeros_like(delta), delta)
        self.speed = self.step_distance / self.dt
        self.progress = self.mileage / self.length
        self.lap_count = t.floor(self.mileage / self.length).long()

        self.idx = idx
        self.hint = idx
        self.s = s_new
        self.offset = offset
        self.fresh = fresh
        self.needs_project = t.zeros_like(fresh)
        self.steps += 1

    # -- speed / heading references ---------------------------------------
    def speed_reference(self):
        """Per-env reference speed: episode ceiling capped by local geometry."""
        t = _require_torch()
        return t.minimum(self.target, self.speed_limit[self.idx])

    def target_heading(self):
        t = _require_torch()
        steer = t.atan2(self.offset, t.full_like(self.offset, self.preview_t))
        return _wrap_angle(self.yaw_ref[self.idx] - steer)

    def yaw_rate_reference(self):
        t = _require_torch()
        return self.kappa[self.idx] * self.speed_reference()

    def report(self) -> dict:
        t = _require_torch()

        def stat(name, value):
            return {name: round(float(value), 4)}

        out = {"curve": self.curve.as_dict(), "seconds": round(self.steps * self.dt, 3)}
        out.update(stat("offset_mean", self.offset.mean()))
        out.update(stat("offset_abs_max", self.offset.abs().max()))
        out.update(stat("speed_mean", self.speed.mean()))
        out.update(stat("progress_mean", self.progress.mean()))
        out.update(stat("lap_count_max", self.lap_count.max()))
        return out


# --------------------------------------------------------------- track spec ---
def _pair(value, default=(0.0, 0.0)):
    """(low, high) coercion that also accepts a single number."""
    try:
        low, high = value
        return float(low), float(high)
    except (TypeError, ValueError):
        if value is None:
            return float(default[0]), float(default[1])
        single = float(value)
        return single, single


def add_track(spec, lap: TrackLap | None = None, *, stride: int = COLLISION_STRIDE,
              geom_name: str = H_FIELD_GEOM):
    """Add the collision height field and the visible-lane texture to a spec.

    ``size[2]`` (elevation) is set to the raster height *span* and ``size[3]``
    (base) to a small positive thickness; the user data are the raster heights
    renormalised to ``[0, 1]``.  Under the plausible MuJoCo readings of
    ``(elevation, base)`` the resulting walkable surface lands within a few
    millimetres of ``route[:, 2]``; ``check_surface()`` measures the compiled
    field instead of assuming a convention.
    """
    import mujoco

    lap = load_lap() if lap is None else lap
    raster = lap.height[::stride, ::stride].astype(np.float64)
    rows, cols = raster.shape
    floor = float(lap.height.min())
    span = float(lap.height.max()) - floor
    span = span if span > 1e-6 else float(H_FIELD_ELEVATION)
    base = float(H_FIELD_BASE)
    data = np.clip((raster - floor) / span, 0.0, 1.0)

    extent = np.array([stride * lap.step * (cols - 1), stride * lap.step * (rows - 1)],
                      dtype=np.float64)
    center = lap.origin + 0.5 * extent

    hfield = spec.add_hfield(
        name=geom_name, nrow=int(rows), ncol=int(cols),
        size=[float(extent[0] / 2), float(extent[1] / 2), float(span), float(base)],
        userdata=data.ravel().tolist())

    texture = spec.add_texture(
        name=f"{geom_name}_road", type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=int(cols), height=int(rows))
    rgb = np.where(lap.road[::stride, ::stride][..., None],
                   np.array(ROAD_TEXTURE_RGB[0], dtype=np.uint8),
                   np.array(ROAD_TEXTURE_RGB[1], dtype=np.uint8))
    texture.data = np.flipud(rgb).tobytes()
    material = spec.add_material(name=f"{geom_name}_surface")
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name

    body = None
    try:
        body = spec.body("terrain")
    except Exception:  # mjlab raises, some versions return None
        body = None
    if body is None:
        body = spec.worldbody
    try:
        planes = [geom for geom in body.geoms
                  if geom.type == mujoco.mjtGeom.mjGEOM_PLANE]
    except Exception:
        planes = []
    if not planes:
        warnings.warn("unity: no plane geom in body 'terrain'; the height field may "
                      "sit on top of an existing floor", RuntimeWarning)
    for geom in planes:
        spec.delete(geom)

    body.add_geom(name=geom_name, type=mujoco.mjtGeom.mjGEOM_HFIELD,
                  hfieldname=hfield.name, material=material.name,
                  pos=(float(center[0]), float(center[1]), 0.0),
                  friction=TRACK_FRICTION)
    return spec


def wheel_geom_ids(model) -> list:
    """Collision geoms of the four passive wheels (the roller's contact patches).

    The gait robot's ``left_foot_collision`` / ``right_foot_collision`` do not
    exist on the roller asset, so the wheels are found through their joints:
    ``passive_{LF,LR,RF,RR}_wheel`` in bodies ``tire..tire_4``.  Exactly four
    wheels are required; a different robot must not silently get track friction.
    """
    import mujoco

    bodies = {}
    for joint in range(int(model.njnt)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint) or ""
        if name.startswith("passive_") and name.endswith("wheel"):
            bodies[name] = int(model.jnt_bodyid[joint])
    if len(bodies) != 4:
        raise RuntimeError(
            f"unity: expected 4 passive wheels, found {len(bodies)} ({sorted(bodies)}); "
            "this track module is for the four-wheel roller XML")
    wheel_bodies = set(bodies.values())
    geoms = [i for i in range(int(model.ngeom)) if int(model.geom_bodyid[i]) in wheel_bodies]
    if not geoms:
        raise RuntimeError("unity: the four passive wheel bodies carry no collision geoms")
    return geoms


def check_surface(env, samples: int = 6, height: float = 2.0) -> dict:
    """Ray-cast the compiled height field and compare it with the raster heights.

    Diagnostic, not corrective: it reports the measured surface so an unexpected
    ``hfield`` ``(elevation, base)`` convention shows up as a number instead of a
    silent spawn/fall offset.  Rays are limited to geom group 0, which is where
    both the height field and the deleted terrain plane lived, so the robot's
    group-2/3 geoms cannot be hit.
    """
    out = {"ok": None, "reason": None, "max_error": None, "samples": []}
    state = getattr(env, "unity", None)
    if state is None:
        out["reason"] = "env.unity is not ready"
        return out
    try:
        import mujoco

        model = getattr(getattr(env, "sim", None), "mj_model", None)
        if not isinstance(model, mujoco.MjModel):
            out["reason"] = "env.sim.mj_model is not a mujoco.MjModel"
            return out
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        lap = state.lap
        indices = set(int(i) for i in np.linspace(0, len(lap.route) - 1, int(samples)))
        indices.add(int(np.argmax(lap.route[:, 2])))          # ramp top
        indices = sorted(indices)
        group = np.zeros(6, dtype=np.uint8)
        group[0] = 1
        for index in indices:
            x, y, z = (float(v) for v in lap.route[index])
            origin = np.array([x, y, z + float(height)])
            geomid = np.zeros(1, dtype=np.int32)
            distance = float(mujoco.mj_ray(model, data, origin,
                                           np.array([0.0, 0.0, -1.0]), group, 1, -1, geomid))
            if (not np.isfinite(distance) or distance < 0.0
                    or distance >= float(height) * 1.5):
                measured = None
            else:
                measured = origin[2] - distance
            out["samples"].append(dict(index=index, expected=round(z, 4),
                                       measured=None if measured is None else round(measured, 4)))
        errors = [abs(item["measured"] - item["expected"])
                  for item in out["samples"] if item["measured"] is not None]
        if not errors:
            out["reason"] = "every ray missed the height field"
            return out
        out["max_error"] = round(max(errors), 4)
        out["ok"] = bool(max(errors) <= H_FIELD_SURFACE_TOL)
    except Exception as error:                          # pragma: no cover - diagnostics
        out["ok"] = None
        out["reason"] = f"{type(error).__name__}: {error}"
    return out


def setup_unity(env, env_ids=None, *, lap_path=None, friction=FRICTION,
                fall_z: float = FALL_Z, fall_up: float = FALL_UP,
                max_speed: float = MAX_SPEED, target_speed: float = TARGET_LAP_SPEED,
                full_steps: float = FULL_STEPS, vision: bool = False,
                play: bool = False, preview: float = PREVIEW_M):
    """Startup event: build the per-env track state and randomise friction."""
    t = _require_torch()
    import mujoco

    lap = load_lap(lap_path)
    env.unity = UnityTrackState(
        lap, env, fall_z=fall_z, fall_up=fall_up, max_speed=max_speed,
        target_speed=target_speed, full_steps=full_steps, vision=vision,
        preview=preview, play=play)

    # The height field is a shared geom at absolute track coordinates (exactly as
    # in train_unity_track.py), so every world must sit at the same origin.
    if float(env.unity.origin_xy.abs().max()) > 1e-6:
        raise RuntimeError(
            "unity: env origins are non-zero; the Unity height field is placed at "
            "absolute track coordinates, so scene.env_spacing must be 0.0")

    model = env.sim.mj_model  # per-world model description
    name_of = lambda i: (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").split("/")[-1]
    track = [i for i in range(model.ngeom) if name_of(i) == H_FIELD_GEOM]
    if not track:
        raise RuntimeError(f"no track geom named {H_FIELD_GEOM!r} in the compiled model; "
                           "apply_unity() must chain add_track into scene.spec_fn")
    wheels = wheel_geom_ids(model)          # asserts there are exactly four
    low, high = _pair(friction)
    mu = t.rand(int(env.num_envs), device=env.device) * (high - low) + low
    env.unity.friction = mu
    env.unity.wheel_geoms = wheels
    rows = t.arange(int(env.num_envs), device=env.device)
    env.sim.model.geom_friction[rows[:, None], track + wheels, 0] = mu[:, None]
    env.unity.surface_check = check_surface(env)
    if env.unity.surface_check.get("ok") is False:
        warnings.warn(f"unity: height-field surface does not match the raster: "
                      f"{env.unity.surface_check}", RuntimeWarning)
    return env.unity


def reset_unity(env, env_ids=None, *, play: bool = False,
                spawn_offset=SPAWN_OFFSET, yaw_noise: float = SPAWN_YAW,
                stand_z: float = STAND_Z, z_jitter=STAND_Z_JITTER):
    """Reset event: place the robot on the route (segment or full-lap stage)."""
    t = _require_torch()
    state = getattr(env, "unity", None)
    if state is None:
        raise RuntimeError("reset_unity ran before setup_unity; check the event config")
    if env_ids is None:
        env_ids = t.arange(int(env.num_envs), device=state.device)
    env_ids = t.as_tensor(env_ids, device=state.device, dtype=t.long).reshape(-1)
    count = int(len(env_ids))
    if count == 0:
        return

    state.refresh_curriculum(env)
    forced = getattr(state, "forced_spawn", None)
    if forced is not None:
        forced = t.as_tensor(forced, device=state.device, dtype=t.long).reshape(-1)
        if len(forced) == count:
            spawn = forced
        elif len(forced) == int(env.num_envs):
            spawn = forced[env_ids]
        else:
            raise ValueError(f"forced spawn has {len(forced)} entries, expected "
                             f"{count} or {env.num_envs}")
        picked = getattr(state, "forced_target", None)
        if picked is None:
            targets = np.full(count, float(state.target_speed_default), dtype=np.float64)
        else:
            picked = t.as_tensor(picked, device=state.device, dtype=t.float32).reshape(-1)
            if len(picked) == count:
                targets = picked.detach().cpu().numpy()
            elif len(picked) == int(env.num_envs):
                targets = picked[env_ids].detach().cpu().numpy()
            else:
                raise ValueError("forced target length does not match the spawn plan")
        indices = spawn.detach().cpu().numpy()
    else:
        indices, targets = spawn_plan(state.lap, state.curve, count, state.epoch,
                                      max_speed=state.max_speed)
    state.epoch += 1
    spawn = t.as_tensor(indices, device=state.device, dtype=t.long)
    target = t.as_tensor(targets, device=state.device, dtype=t.float32)

    route = state.route[spawn]
    tangent = state.tangent[spawn]
    left = t.stack((-tangent[:, 1], tangent[:, 0]), dim=-1)
    if play:
        offset = t.zeros(count, device=state.device)
    else:
        low, high = _pair(spawn_offset)
        offset = t.rand(count, device=state.device) * (high - low) + low
    xy = route[:, :2] + offset[:, None] * left + state.origin_xy
    jitter_low, jitter_high = _pair(z_jitter)
    jitter = t.rand(count, device=state.device) * (jitter_high - jitter_low) + jitter_low
    z = route[:, 2] + float(stand_z) + jitter

    yaw = state.yaw_ref[spawn].clone()
    if not play:
        yaw = yaw + (t.rand(count, device=state.device) * 2.0 - 1.0) * float(yaw_noise)
    pitch = -t.atan(state.grade[spawn])

    robot = env.scene["robot"]
    pose = robot.data.default_root_state[env_ids].clone()
    pose[:, 0] = xy[:, 0]
    pose[:, 1] = xy[:, 1]
    pose[:, 2] = z
    pose[:, 3:7] = _quat_yaw_pitch(yaw, pitch)
    pose[:, 7:13] = 0.0
    robot.write_root_link_pose_to_sim(pose[:, :7], env_ids=env_ids)
    robot.write_root_link_velocity_to_sim(pose[:, 7:13], env_ids=env_ids)

    state.idx[env_ids] = spawn
    state.hint[env_ids] = spawn
    state.spawn[env_ids] = spawn
    state.segment[env_ids] = state.labels[spawn]
    state.s[env_ids] = state.s_table[spawn]
    state.mileage[env_ids] = state.s_table[spawn]
    state.offset[env_ids] = offset
    state.target[env_ids] = target
    state.needs_project[env_ids] = True
    state.fresh[env_ids] = True
    state.vision_est[env_ids] = 0.0
    state.lost[env_ids] = 0
    return spawn


# ------------------------------------------------------------- terminations ---
def force_spawn(env, indices, targets=None):
    """Evaluator hook: pin the next reset(s) to explicit route indices.

    ``indices`` may be per reset call (len == env_ids) or per environment
    (len == num_envs).  ``targets`` is the matching per-episode speed target.
    """
    t = _require_torch()
    state = getattr(env, "unity", None)
    if state is None:
        raise RuntimeError("force_spawn needs setup_unity to have run")
    state.forced_spawn = t.as_tensor(indices, device=state.device,
                                     dtype=t.long).reshape(-1)
    state.forced_target = (None if targets is None else
                           t.as_tensor(targets, device=state.device,
                                       dtype=t.float32).reshape(-1))
    return state.forced_spawn


def clear_forced_spawn(env):
    """Drop the pinned spawns and go back to the curriculum plan."""
    state = getattr(env, "unity", None)
    if state is not None:
        state.forced_spawn = None
        state.forced_target = None


def unity_fallen(env):
    """Fallen when the trunk is close to the LOCAL terrain surface, or tipped."""
    t = _require_torch()
    state = getattr(env, "unity", None)
    robot = env.scene["robot"]
    up = -robot.data.projected_gravity_b[:, 2]
    if state is None:  # honest fallback: flat-floor behaviour
        height = robot.data.root_link_pos_w[:, 2]
        return fall_mask(height, up)
    xy = robot.data.root_link_pos_w[:, :2] - state.origin_xy
    surface, _inside = state.surface_height(xy)
    z_relative = robot.data.root_link_pos_w[:, 2] - surface
    return fall_mask(z_relative, up, state.fall_z, state.fall_up)


def unity_off_track(env):
    """Out of bounds: off the visible lane, outside the raster, or through it."""
    t = _require_torch()
    state = getattr(env, "unity", None)
    if state is None:
        return t.zeros(int(env.num_envs), dtype=t.bool, device=env.device)
    robot = env.scene["robot"]
    xy = robot.data.root_link_pos_w[:, :2] - state.origin_xy
    surface, inside = state.surface_height(xy)
    z_relative = robot.data.root_link_pos_w[:, 2] - surface
    on_lane = state.on_track(xy) & inside
    sank = z_relative < -0.05
    grace = env.episode_length_buf.to(z_relative.dtype) > OFF_TRACK_GRACE_STEPS
    return (~on_lane | sank) & grace


# ---------------------------------------------------------------- command -----
def _action_dim(env) -> int:
    manager = env.action_manager
    dim = getattr(manager, "total_action_dim", None)
    if dim is None:
        dim = manager.action.shape[1]
    return int(dim)


def _zero_attr(obj, name, env_ids, fill=0.0):
    value = getattr(obj, name, None)
    if value is None:
        return
    try:
        value[env_ids] = fill
    except (TypeError, IndexError, RuntimeError):
        pass


@lru_cache(maxsize=1)
def command_classes():
    """Build (cfg, term) classes against the mjlab version in this environment."""
    t = _require_torch()
    from dataclasses import dataclass as dc

    from mjlab_microduck.tasks import mdp

    class UnityTrackCommand(mdp.VelocityCommandCommandOnly):
        """Commands the policy along the Unity route.

        obs[48:51] stays ``[drive, 0, clip(heading error, +-0.5)]``, exactly like
        the roller course, so the 61 -> 14 policy contract is unchanged.  The
        reward side additionally receives the unclipped error, the signed
        cross-track offset, the physical speed reference and its feed-forward
        yaw rate.
        """

        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.env = env
            self.dt = float(env.step_dt)
            self.stage = cfg.stage
            self.vision = bool(cfg.vision)
            self.episodes = 0
            count = int(self.num_envs)
            self.tick = t.zeros(count, dtype=t.long, device=self.device)
            self.prev_error = t.zeros(count, device=self.device)
            # The command manager may be built before the action manager, so the
            # previous-action buffer is allocated lazily on first use.
            self.prev_action = None
            self.vision_est = t.zeros(count, device=self.device)
            # "no camera frame yet" counts as lost, so vision never starts from
            # a zero estimate that looks like a valid measurement.
            self.lost = (t.full((count,), VISION_LOST_LIMIT, dtype=t.long, device=self.device)
                         if self.vision else t.zeros(count, dtype=t.long, device=self.device))
            self.prev_lost = self.lost.clone()
            self.cache: dict = {}
            self.capture_terms = False
            self.last_terms = None
            env.unity_command = self

        def _prev_action_buffer(self, env):
            """Allocate the previous-action buffer once the action manager exists."""
            dim = _action_dim(env)
            if (self.prev_action is None
                    or self.prev_action.shape[0] != int(self.num_envs)
                    or self.prev_action.shape[1] != dim):
                self.prev_action = t.zeros((int(self.num_envs), dim), device=self.device)
            return self.prev_action

        # -- lifecycle -----------------------------------------------------
        def _resample_command(self, env_ids) -> None:
            if not isinstance(env_ids, t.Tensor):
                env_ids = t.as_tensor(env_ids, device=self.device, dtype=t.long)
            self.vel_command_b[env_ids] = 0.0
            _zero_attr(self, "is_heading_env", env_ids, False)
            _zero_attr(self, "is_standing_env", env_ids, False)
            _zero_attr(self, "is_world_env", env_ids, False)
            self.tick[env_ids] = 0
            self.prev_error[env_ids] = 0.0
            if self.prev_action is not None:
                self.prev_action[env_ids] = 0.0
            self.vision_est[env_ids] = 0.0
            # Vision waits for a real frame: lost starts at the limit (dead).
            self.lost[env_ids] = VISION_LOST_LIMIT if self.vision else 0
            self.prev_lost[env_ids] = 0
            # Do not clear self.cache here: a local reset would otherwise blank
            # the reward inputs of every other world for one step.
            if getattr(self.env, "unity", None) is not None:
                self.env.unity.needs_project[env_ids] = True

        def _update_command(self) -> None:
            state = getattr(self.env, "unity", None)
            if state is None:
                raise RuntimeError("unity: command term updated before setup_unity")
            state.update(self.env)

            speed = state.speed_reference()
            target = state.target_heading()
            error = _wrap_angle(target - self._yaw())
            yaw_rate = state.yaw_rate_reference()

            drive = (DRIVE_RANGE * speed / max(state.max_speed, 1e-6)).clamp(0.0, DRIVE_RANGE)
            if self.vision:
                self._refresh_camera(state)
                observed_error = observed_heading(error, self.vision_est, self.lost,
                                                  vision=True)
                _gated, alive = vision_gate(self.vision_est, self.lost)
                observed_drive = t.where(alive, drive, t.zeros_like(drive))
            else:
                observed_error, observed_drive = error, drive

            self.vel_command_b[:, 0] = observed_drive
            self.vel_command_b[:, 1] = 0.0
            self.vel_command_b[:, 2] = observed_error.clamp(-0.5, 0.5)
            cosine, sine = t.cos(self._yaw()), t.sin(self._yaw())
            self.vel_command_w[:, 0] = cosine * observed_drive
            self.vel_command_w[:, 1] = sine * observed_drive
            self.vel_command_w[:, 2] = self.vel_command_b[:, 2]

            discontinuity = self.tick.eq(0) | state.fresh
            self.cache = dict(
                drive=observed_drive, brake=t.zeros_like(error, dtype=t.bool),
                target=target, error=error, yaw_ref_rate=yaw_rate,
                speed_ref=speed, offset=state.offset,
                track=t.ones_like(error, dtype=t.bool),
                discontinuity=discontinuity,
                tangent=state.yaw_ref[state.idx],
                truth_error=error)
            if self.vision:
                self.cache["observed_error"] = observed_error
            self.tick += 1

        def _refresh_camera(self, state):
            """Refresh the camera estimate; the true pose error is never passed in.

            An injected ``env.vision_proxy`` must render/estimate on its own and
            return ``(estimate, lost)``; it deliberately does not receive truth.
            """
            proxy = getattr(self.env, "vision_proxy", None)
            if proxy is not None:            # host-supplied estimator override
                estimate, lost = proxy(self.env)
                self.prev_lost = self.lost
                self.vision_est = t.as_tensor(estimate, device=self.device,
                                              dtype=t.float32).reshape(-1)
                self.lost = t.as_tensor(lost, device=self.device).to(self.lost.dtype).reshape(-1)
                return

            self.prev_lost = self.lost.clone()
            refresh = self.tick.remainder(2).eq(0)
            if not bool(refresh.any()):
                return
            lap = state.lap
            pose = self.env.scene["robot"].data.root_link_pos_w
            local = pose[:, :2] - state.origin_xy
            yaw = self._yaw()
            height, _inside = lap.height_at(local[:, 0].detach().cpu().numpy(),
                                            local[:, 1].detach().cpu().numpy())
            height = np.asarray(height)
            local_np = local.detach().cpu().numpy()
            yaw_np = yaw.detach().cpu().numpy()
            for i in refresh.nonzero().flatten().tolist():
                _error_px, estimate = vision_frame(
                    lap, float(local_np[i, 0]), float(local_np[i, 1]),
                    float(height[i]), float(yaw_np[i]))
                if estimate is None:
                    self.lost[i] = int(self.lost[i]) + 1
                    continue
                self.lost[i] = 0
                self.vision_est[i] = VISION_SMOOTH * float(self.vision_est[i]) \
                    + (1.0 - VISION_SMOOTH) * float(estimate)

        # -- reward bridge --------------------------------------------------
        def batch(self, env) -> "TrackBatch":
            robot = env.scene["robot"]
            action = env.action_manager.action
            c = self.cache
            if not c:  # reward evaluated before the first command update
                zeros = t.zeros(robot.data.root_link_pos_w.shape[0], device=self.device)
                c = dict(speed_ref=zeros, error=zeros, yaw_ref_rate=zeros,
                         offset=zeros, brake=zeros.bool(),
                         track=~zeros.bool(), discontinuity=~zeros.bool())
            return TrackBatch(
                up=-robot.data.projected_gravity_b[:, 2],
                vx=robot.data.root_link_lin_vel_b[:, 0],
                vy=robot.data.root_link_lin_vel_b[:, 1],
                speed_ref=c["speed_ref"], error=c["error"],
                prev_error=self.prev_error, yaw_rate=robot.data.root_link_ang_vel_w[:, 2],
                yaw_ref_rate=c["yaw_ref_rate"],
                action_delta=action - self._prev_action_buffer(env),
                offset=c["offset"], coast_path=t.zeros_like(c["error"]),
                coast_budget=t.zeros_like(c["error"]), brake=c["brake"],
                track=c["track"], discontinuity=c["discontinuity"],
                fallen=unity_fallen(env))

        def reward(self, env):
            batch = self.batch(env)
            module = reward_module()
            if module is not None:
                self.last_terms = module.terms(batch, env.step_dt) \
                    if getattr(self, "capture_terms", False) else None
                value = module.reward(batch, env.step_dt)
            else:
                self.last_terms = _fallback_terms(batch, env.step_dt) \
                    if getattr(self, "capture_terms", False) else None
                value = _fallback_reward(batch, env.step_dt)
            self.prev_error = batch.error.detach().clone()
            self.prev_action = env.action_manager.action.detach().clone()
            return value

        # -- helpers --------------------------------------------------------
        def _yaw(self):
            quat = self.env.scene["robot"].data.root_link_quat_w
            w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
            return t.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        def control_source(self) -> str:
            return "camera" if self.vision else "truth"

    @dc(kw_only=True)
    class UnityTrackCommandCfg(mdp.VelocityCommandCommandOnlyCfg):
        stage: str = "auto"
        vision: bool = False

        def build(self, env):
            return UnityTrackCommand(self, env)

    return UnityTrackCommandCfg, UnityTrackCommand


# ---------------------------------------------------------------- rewards -----
@dataclass
class TrackBatch:
    """Same fields as ``rewards.Batch`` so the shared recipe can be reused."""

    up: object
    vx: object
    vy: object
    speed_ref: object
    error: object
    prev_error: object
    yaw_rate: object
    yaw_ref_rate: object
    action_delta: object
    offset: object
    coast_path: object
    coast_budget: object
    brake: object
    track: object
    discontinuity: object
    fallen: object


_reward_cache: dict = {}


def reward_module():
    """The project's shared reward recipe (``rl_v1/rewards.py``), if importable."""
    if "module" in _reward_cache:
        return _reward_cache["module"]
    if str(RL_V1) not in sys.path:
        sys.path.insert(0, str(RL_V1))
    try:
        import rewards as module
    except Exception:
        module = None
    _reward_cache["module"] = module
    return module


def _fallback_terms(batch: "TrackBatch", dt: float = 0.02):
    t = _require_torch()
    error = _wrap_angle(batch.error)
    planar = t.sqrt(batch.vx.square() + batch.vy.square())
    moving = batch.speed_ref > 0.05
    ratio = (batch.vx / batch.speed_ref.clamp_min(0.05)).clamp(-1.0, 1.0)
    progress = t.where(moving, ratio.relu() * t.cos(error).clamp_min(0.0),
                       t.zeros_like(error))
    heading = 1.0 / (1.0 + (error / math.radians(10.0)).square())
    speed = t.where(moving, 1.0 / (1.0 + ((batch.vx - batch.speed_ref) / 0.10).square()),
                    t.zeros_like(error))
    upright = 1.0 / (1.0 + ((1.0 - batch.up.clamp(-1.0, 1.0)) / 0.055).square())
    fall = batch.fallen.to(batch.vx.dtype)
    terms = dict(progress=progress, heading=heading, speed=speed, upright=upright,
                 lateral=1.0 - 1.0 / (1.0 + (batch.vy / 0.10).square()), fall=fall)
    return {k: (t.where(batch.fallen, t.zeros_like(v), v) if k != "fall" else v)
            for k, v in terms.items()}


def _fallback_reward(batch: "TrackBatch", dt: float = 0.02):
    terms = _fallback_terms(batch, dt)
    weights = dict(progress=3.0, heading=3.5, speed=1.5, upright=2.0, lateral=-0.6, fall=-20.0)
    return sum(weights[name] * (value / dt if name == "fall" else value)
               for name, value in terms.items())


def unity_reward(env):
    """Single reward term: the shared roller recipe, scored on the Unity route."""
    term = getattr(env, "unity_command", None)
    if term is None:
        raise RuntimeError("unity_reward found no unity command term on the env")
    return term.reward(env)


# ------------------------------------------------------------ integration -----
def _chain_spec_fn(holder, lap: TrackLap, stride: int):
    previous = getattr(holder, "spec_fn", None)
    if getattr(holder, "_unity_track_spec", False):
        return
    if previous is None:
        holder.spec_fn = lambda spec: add_track(spec, lap, stride=stride)
    else:
        def chained(spec, _previous=previous):
            result = _previous(spec)
            target = result if result is not None else spec
            add_track(target, lap, stride=stride)
            return target
        holder.spec_fn = chained
    try:
        holder._unity_track_spec = True
    except Exception:
        pass


def _copy_fields(target_cls, source) -> dict:
    """Copy shared, init=True dataclass fields from a command cfg to a new class."""
    import dataclasses as dc
    target_fields = ({field.name for field in dc.fields(target_cls) if field.init}
                     if dc.is_dataclass(target_cls) else set())
    try:
        fields = dc.fields(source)
    except TypeError:
        fields = []
    if not fields:
        return {name: value for name, value in vars(source).items()
                if name in target_fields}
    return {field.name: getattr(source, field.name) for field in fields
            if field.name in target_fields and field.init}


def apply_unity(cfg, *, lap_path=None, command_name: str | None = None,
                stage: str = "auto", vision: bool = False, play: bool = False,
                friction=FRICTION, spawn_offset=SPAWN_OFFSET, yaw_noise: float = SPAWN_YAW,
                stand_z: float = STAND_Z, z_jitter=STAND_Z_JITTER,
                fall_z: float = FALL_Z, fall_up: float = FALL_UP,
                max_speed: float = MAX_SPEED, target_speed: float = TARGET_LAP_SPEED,
                full_steps: float = FULL_STEPS, preview: float = PREVIEW_M,
                terrain_stride: int = COLLISION_STRIDE,
                reset_event: str | None = "reset_base",
                reward_name: str | None = None, reward_weight: float = 1.0,
                drop_terminations=("out_of_terrain_bounds",),
                sim_limits=(160, 600), episode_s: float | None = None):
    """Patch a mjlab env config so the robot trains on the Unity track0 scene.

    Parameters
    ----------
    cfg : ManagerBasedRlEnvCfg
        Usually ``roller_env.make_cfg(...)``.  Mutated in place and returned.
    lap_path : str | Path | None
        Defaults to ``../../unity_track/unity_track0_lap.npz`` next to rl_v1,
        falling back to the original Unity asset directory.
    command_name : str | None
        Command term to replace.  ``None`` picks ``"roller"`` if present, else
        ``"twist"``.  The observation terms keep pointing at that name.
    reset_event : str | None
        Reset event to replace so the robot spawns on the route (default
        ``"reset_base"``).  ``None`` adds a separate ``"unity_spawn"`` event and
        leaves the existing one alone.
    vision : bool
        Replace the observed heading error with the raster-camera estimate.
        Truth stays in the reward/evaluator only.

    Notes
    -----
    * The collision field replaces the flat terrain plane; the plane must be
      removed, otherwise the robot never touches the ramp.
    * ``scene.env_spacing`` is set to 0 so the heightfield lives at absolute
      track coordinates, as in ``train_unity_track.py``.  Envs share the same
      world coordinates because mjlab runs them in separate ``mj_data``.
    """
    t = _require_torch()
    from mjlab.managers import EventTermCfg, RewardTermCfg, TerminationTermCfg
    from mjlab.managers.event_manager import requires_model_fields

    lap = load_lap(lap_path)
    scene = cfg.scene

    # -- scene / terrain ----------------------------------------------------
    terrain = getattr(scene, "terrain", None)
    if terrain is not None:
        if hasattr(terrain, "terrain_type"):
            terrain.terrain_type = "plane"
        if hasattr(terrain, "terrain_generator"):
            terrain.terrain_generator = None
    if hasattr(scene, "env_spacing"):
        scene.env_spacing = 0.0
    else:  # keep the shared-track assumption explicit
        try:
            scene.env_spacing = 0.0
        except Exception:
            pass
    _chain_spec_fn(scene, lap, int(terrain_stride))

    # -- sim limits ---------------------------------------------------------
    for field, value in (("nconmax", sim_limits[0]), ("njmax", sim_limits[1])):
        if value and hasattr(getattr(cfg, "sim", None), field):
            setattr(cfg.sim, field, int(value))

    # -- events -------------------------------------------------------------
    setup = requires_model_fields("geom_friction")(setup_unity)
    timeline = _pair(friction)
    spawn_range = _pair(spawn_offset)
    jitter_range = _pair(z_jitter)
    cfg.events["unity_track"] = EventTermCfg(
        func=setup, mode="startup",
        # Pass the already-resolved absolute path: re-resolving a relative
        # lap_path inside the startup event could pick a different file (or none)
        # if the training script changed directory in between.
        params=dict(lap_path=str(lap.path),
                    friction=timeline, fall_z=float(fall_z), fall_up=float(fall_up),
                    max_speed=float(max_speed), target_speed=float(target_speed),
                    full_steps=float(full_steps), vision=bool(vision), play=bool(play),
                    preview=float(preview)))
    spawn_event = EventTermCfg(
        func=reset_unity, mode="reset",
        params=dict(play=bool(play), spawn_offset=spawn_range,
                    yaw_noise=float(yaw_noise), stand_z=float(stand_z),
                    z_jitter=jitter_range))
    if reset_event is not None:
        cfg.events[reset_event] = spawn_event
    else:
        cfg.events["unity_spawn"] = spawn_event

    # -- terminations -------------------------------------------------------
    cfg.terminations["unity_fall"] = TerminationTermCfg(func=unity_fallen, time_out=False)
    cfg.terminations["unity_off_track"] = TerminationTermCfg(
        func=unity_off_track, time_out=False)
    for name in tuple(drop_terminations or ()):
        cfg.terminations.pop(name, None)

    # -- command ------------------------------------------------------------
    names = list(getattr(cfg, "commands", {}).keys())
    if command_name is None:
        command_name = "roller" if "roller" in names else ("twist" if "twist" in names else None)
    if command_name is None:
        raise ValueError(f"apply_unity found no command term in {names}")
    base_command = cfg.commands[command_name]
    command_cfg_cls, _command_cls = command_classes()
    kwargs = _copy_fields(command_cfg_cls, base_command)
    kwargs["stage"] = str(stage)
    kwargs["vision"] = bool(vision)
    cfg.commands[command_name] = command_cfg_cls(**kwargs)

    # -- reward -------------------------------------------------------------
    name = reward_name or command_name
    term = RewardTermCfg(func=unity_reward, weight=float(reward_weight))
    if name in getattr(cfg, "rewards", {}):
        cfg.rewards[name] = term
    else:
        cfg.rewards["unity_track"] = term

    if episode_s is not None:
        cfg.episode_length_s = float(episode_s)
    return cfg


def describe_unity(env) -> dict:
    """One dict for the trainer log: lap, curriculum and current per-env state."""
    state = getattr(env, "unity", None)
    if state is None:
        return dict(ready=False)
    out = dict(ready=True, lap=state.lap.describe(), friction=(float(state.friction.min()),
                                                             float(state.friction.max()))
               if hasattr(state, "friction") else None,
               surface=getattr(state, "surface_check", None),
               wheel_geoms=len(getattr(state, "wheel_geoms", ()) or ()),
               vision=state.vision, control="camera" if state.vision else "truth",
               target_lap_speed=TARGET_LAP_SPEED)
    out.update(state.report())
    return out
