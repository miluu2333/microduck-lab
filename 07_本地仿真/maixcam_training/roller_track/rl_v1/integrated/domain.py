"""Domain randomisation for the MaixCAM Duck passive-roller course.

One entry point, called from ``roller_env.make_cfg`` right before it returns::

    import domain
    ...
    domain.apply_domain(cfg, level, play=play)
    return cfg

What this module owns
---------------------
1. **Floor + tyre friction, written on BOTH sides of the contact.**
   MuJoCo mixes the two geoms of a contact with the element-wise **maximum**
   (``condim``/``solref`` mixing aside, friction is ``max(g1, g2)`` when the two
   geoms share the same priority).  So randomising only the tyre (or only the
   floor) is a silent no-op as soon as the other side keeps the XML default of
   1.0 -- exactly the trap the task calls out.  ``surface_friction`` samples one
   *combined* coefficient per episode and writes the identical value into the
   floor geoms AND the four tyre collision geoms, which makes the effective
   contact friction exactly the sampled value.  This mirrors
   ``train_mobility.traction_and_ramp``, which does the same for the PLA feet.
2. **Everything else is reused, never duplicated**: the reference
   ``randomize_wheel_friction`` (bearing drag, absolute/non-accumulating),
   ``randomize_com`` / ``randomize_head_com`` (CoM), ``randomize_mass_inertia``
   (mass + inertia), ``encoder_bias`` (encoder/action offset), ``push_robot``
   (velocity pushes), and the IMU misalignment observation functions.  Missing
   items raise instead of silently degrading the schedule.
3. **Actuator envelope is respected.**  Only the low side of ``vin_range`` is
   moved (never below ``vin_min`` = 5.4 V), the configured upper bound is never
   raised, and the lag stays within ``DELAY_CAP`` (8 physics steps = 40 ms).
   Rated limits (``kp_fw``, ``forcerange``, current limits, ``vin_min``) are
   never touched.
4. **Staged low friction.**  ``level`` is a float 0..1, a named surface
   (grip/smooth/low/slick/ice), or a dict carrying ``stages`` for a curriculum
   that lowers the surface friction and bearing drag over training.
5. **Per-environment proof.**  ``surface_friction`` records what it sampled on
   the env; ``verify_domain(env)`` reads the *model* back and checks that every
   world really got the sampled value on both sides, that the max-mixed
   effective friction equals the target, that the values are inside the current
   range and differ between worlds, that bearing drag was sampled per wheel,
   that the actuator envelope was not exceeded, and that play really pinned or
   dropped what it claims.

Units / conventions
-------------------
* friction: dimensionless Coulomb coefficient (slide component only).
* bearing drag: ``dof_frictionloss`` on the four passive wheel joints, N*m.
* voltage: volts, bounded below by the actuator's ``vin_min``.
* lag: physics steps of 5 ms (``motor_lag_ms`` / 5).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Any

import torch

# ---------------------------------------------------------------------------
# Optional mjlab imports.  The pure part of this module (plans, sampling,
# verification, tests) must stay importable without a simulator, so these are
# soft imports; the real classes are used whenever mjlab is installed.
# ---------------------------------------------------------------------------
try:  # pragma: no cover - exercised in the training venv
    from mjlab.managers import CurriculumTermCfg as _CurriculumTermCfg
    from mjlab.managers import EventTermCfg as _EventTermCfg
except Exception:  # pragma: no cover
    _EventTermCfg = None
    _CurriculumTermCfg = None

try:  # pragma: no cover - the decorator declares model fields to expand
    from mjlab.managers.event_manager import requires_model_fields as _requires_model_fields
except Exception:  # pragma: no cover
    def _requires_model_fields(*fields_):
        def decorate(func):
            func.required_model_fields = tuple(fields_)
            return func

        return decorate


__all__ = [
    "DomainPlan",
    "STAGE_NAMES",
    "apply_domain",
    "resolve_plan",
    "resolve_stages",
    "surface_friction",
    "resolve_geom_ids",
    "write_surface_friction",
    "effective_contact_friction",
    "domain_stage_curriculum",
    "verify_domain",
    "plan_dict",
]

# ---------------------------------------------------------------------------
# Bounds.  VIN_FLOOR / VIN_HI_CAP / DELAY_CAP are hardware-envelope guards:
# domain randomisation may not cross them, and none of them is a rated torque or
# current limit (those are never written by this module at all).
# ---------------------------------------------------------------------------
VIN_FLOOR = 5.4          # 1910_m6 low-voltage floor used by roller_env
VIN_HI_CAP = 6.15        # configured upper bound; never raised above this
VIN_DROP_CAP = 0.35      # max modelled supply-sag gain
DELAY_FLOOR = 1          # physics steps
DELAY_CAP = 8            # 8 * 5 ms = 40 ms = two 20 ms control steps
MASS_MIN = 0.90          # mass/inertia scale floor used by the stage table
MASS_MAX = 1.10
MU_MAX = 2.0             # sanity bound for a friction coefficient
BEARING_MAX = 0.02       # sanity bound for wheel-bearing drag, N*m

# MuJoCo takes max(g1,g2) per component for a contact between two equal-priority
# geoms: the module therefore writes the SAME value on the ground and the tyre.
# The patterns are searched inside the compiled body/joint name so an entity
# prefix (``robot/tire``) or a namespace cannot silently hide the tyres.
WHEEL_BODY_PATTERN = r"(tire|wheel)"
GROUND_BODY_PATTERN = r"(terrain|ground|floor|plane)"
PASSIVE_WHEEL_JOINT = r"passive_.*wheel"

# Named surfaces ordered by increasing slipperiness.  ``level`` is the linear
# interpolation parameter between the first and the last anchor.
STAGE_NAMES = ("grip", "smooth", "low", "slick", "ice")
_ANCHOR_LEVEL = {"grip": 0.0, "smooth": 0.25, "low": 0.50, "slick": 0.75, "ice": 1.0}
_ALIASES = {
    "nominal": "grip", "default": "grip", "dry": "grip", "high": "grip",
    "mid": "smooth", "medium": "smooth",
    "wet": "low", "damp": "low",
    "very_low": "slick", "slippery": "slick",
    "min": "ice", "icy": "ice",
}
# Combined friction (floor and tyre together) per anchor, dimensionless.
_ANCHOR_FRICTION = {
    "grip": (0.55, 0.80),
    "smooth": (0.35, 0.55),
    "low": (0.20, 0.35),
    "slick": (0.10, 0.20),
    "ice": (0.04, 0.10),
}
# Wheel-bearing drag (dof_frictionloss, N*m) per anchor.  course.json ships
# (0.0015, 0.0030) as the real-hardware estimate; a slippery, smooth floor rolls
# further because tyre deformation losses drop, so the band is lowered with the
# surface while the bearing itself keeps a physical floor.
_ANCHOR_BEARING = {
    "grip": (0.0015, 0.0030),
    "smooth": (0.0012, 0.0026),
    "low": (0.0009, 0.0020),
    "slick": (0.0006, 0.0015),
    "ice": (0.0004, 0.0010),
}
DEFAULT_TOTAL_STEPS = 24 * 2000   # same scale as the reference curricula (24 steps/iter)


def _mid(lo: float, hi: float) -> float:
    return 0.5 * (float(lo) + float(hi))


def _lerp(level: float, table: dict[str, tuple[float, float]]) -> tuple[float, float]:
    """Piecewise-linear interpolation of a (lo, hi) band over the anchor levels."""
    anchors = [(i, _ANCHOR_LEVEL[name], table[name]) for i, name in enumerate(STAGE_NAMES)]
    anchors.sort(key=lambda item: item[1])
    if level <= anchors[0][1]:
        return tuple(anchors[0][2])          # type: ignore[return-value]
    if level >= anchors[-1][1]:
        return tuple(anchors[-1][2])         # type: ignore[return-value]
    for (_, l0, band0), (_, l1, band1) in zip(anchors, anchors[1:]):
        if level <= l1:
            w = (level - l0) / (l1 - l0)
            lo = band0[0] + (band1[0] - band0[0]) * w
            hi = band0[1] + (band1[1] - band0[1]) * w
            return (float(lo), float(hi))
    raise AssertionError("unreachable")      # pragma: no cover


@dataclass(frozen=True)
class DomainPlan:
    """Resolved domain-randomisation envelope for one call to ``apply_domain``.

    All fields are plain numbers so the object can be stored inside an
    ``EventTermCfg.params`` dict (and deep-copied by the manager) and printed in
    a REPORT without touching the simulator.
    """

    level: float                       # 0 (grip) .. 1 (ice)
    stage: str                         # nearest named surface
    friction: tuple[float, float]      # combined floor+tyre slide friction
    bearing: tuple[float, float]       # wheel-bearing drag, N*m
    vin_sag_v: float                   # how far below the configured low bound
    vin_drop_gain: tuple[float, float]
    delay: tuple[int, int]             # actuator lag, physics steps
    push_mps: tuple[float, float]      # symmetric push amplitude, m/s
    imu_deg: float                     # IMU mounting misalignment, degrees
    encoder_bias: tuple[float, float]  # symmetric encoder/action offset, rad
    mass_scale: tuple[float, float]    # mass + inertia scale
    play: bool = False

    def as_dict(self) -> dict[str, Any]:
        return plan_dict(self)


def _stage_for(level: float) -> str:
    return min(STAGE_NAMES, key=lambda name: abs(_ANCHOR_LEVEL[name] - level))


def _validate(plan: DomainPlan) -> DomainPlan:
    lo, hi = plan.friction
    if not (0.0 < lo <= hi <= MU_MAX):
        raise ValueError(f"friction band must satisfy 0 < lo <= hi <= {MU_MAX}: {plan.friction}")
    blo, bhi = plan.bearing
    if not (0.0 <= blo <= bhi <= BEARING_MAX):
        raise ValueError(f"bearing band must satisfy 0 <= lo <= hi <= {BEARING_MAX}: {plan.bearing}")
    dlo, dhi = plan.delay
    if not (0 <= dlo <= dhi):   # apply_domain caps the upper bound at DELAY_CAP
        raise ValueError(f"delay band must satisfy 0 <= lo <= hi: {plan.delay}")
    plo, phi = plan.push_mps
    if not (0.0 <= plo <= phi <= 1.0):
        raise ValueError(f"push band must satisfy 0 <= lo <= hi: {plan.push_mps}")
    vlo, vhi = plan.vin_drop_gain
    if not (0.0 <= vlo <= vhi <= VIN_DROP_CAP):
        raise ValueError(f"vin_drop_gain must satisfy 0 <= lo <= hi <= {VIN_DROP_CAP}: {plan.vin_drop_gain}")
    mlo, mhi = plan.mass_scale
    if not (MASS_MIN <= mlo <= mhi <= MASS_MAX):
        raise ValueError(f"mass_scale must stay within [{MASS_MIN}, {MASS_MAX}]: {plan.mass_scale}")
    elo, ehi = plan.encoder_bias
    if not (0.0 <= elo <= ehi):
        raise ValueError(f"encoder_bias must be non-negative and ordered: {plan.encoder_bias}")
    if plan.vin_sag_v < 0.0:
        raise ValueError("vin_sag_v must be >= 0")
    if plan.imu_deg < 0.0:
        raise ValueError("imu_deg must be >= 0")
    return plan


def _anchor_plan(level: float, play: bool = False) -> DomainPlan:
    level = float(level)
    friction = _lerp(level, _ANCHOR_FRICTION)
    bearing = _lerp(level, _ANCHOR_BEARING)
    delay_hi = min(DELAY_CAP, 6 + int(round(2.0 * level)))
    plan = DomainPlan(
        level=level,
        stage=_stage_for(level),
        friction=friction,
        bearing=bearing,
        vin_sag_v=0.30 * level,
        vin_drop_gain=(0.0, min(VIN_DROP_CAP, 0.20 + 0.15 * level)),
        delay=(2, max(3, delay_hi)),
        push_mps=(0.20 + 0.05 * level, 0.20 + 0.05 * level),
        imu_deg=6.0 + 2.0 * level,
        encoder_bias=(0.015 + 0.0075 * level, 0.015 + 0.0075 * level),
        mass_scale=(0.95 - 0.02 * level, 1.05 + 0.02 * level),
        play=bool(play),
    )
    return _validate(plan)


def _pin(plan: DomainPlan) -> DomainPlan:
    """Evaluation mode: pin the surface so trials differ only in spawn state."""
    flo, fhi = plan.friction
    blo, bhi = plan.bearing
    return replace(
        plan,
        friction=(_mid(flo, fhi), _mid(flo, fhi)),
        bearing=(_mid(blo, bhi), _mid(blo, bhi)),
        play=True,
    )


def _coerce_pair(name: str, value: Any) -> tuple:
    try:
        seq = tuple(value)
    except TypeError:
        seq = (value, value)
    if len(seq) == 1:
        seq = (seq[0], seq[0])
    if len(seq) != 2:
        raise ValueError(f"{name} needs two values, got {value!r}")
    if name == "delay":
        return tuple(int(round(float(v))) for v in seq)
    return tuple(float(v) for v in seq)


_PAIR_FIELDS = {"friction", "bearing", "vin_drop_gain", "push_mps", "encoder_bias", "mass_scale"}
_SCALAR_FIELDS = {"level", "vin_sag_v", "imu_deg"}
_INT_FIELDS = {"delay"}


def _override_plan(plan: DomainPlan, overrides: dict[str, Any]) -> DomainPlan:
    """Apply explicit numeric overrides on top of an interpolated plan."""
    data: dict[str, Any] = {}
    for key, value in overrides.items():
        if key not in DomainPlan.__dataclass_fields__:
            raise ValueError(f"unknown domain override {key!r}")
        if key in ("play", "stage"):
            raise ValueError(f"{key!r} is derived and cannot be overridden")
        if key in _PAIR_FIELDS:
            data[key] = _coerce_pair(key, value)
        elif key in _INT_FIELDS:
            data[key] = _coerce_pair(key, value)
        elif key in _SCALAR_FIELDS:
            data[key] = float(value)
        else:  # pragma: no cover - defensive
            raise ValueError(f"unsupported override {key!r}")
    out = replace(plan, **data)
    return _validate(replace(out, stage=_stage_for(out.level)))


def resolve_plan(level: Any = 0.0, play: bool = False) -> DomainPlan:
    """Turn the public ``level`` argument into a validated :class:`DomainPlan`.

    ``level`` accepts a float in [0, 1], a surface name
    (``grip/smooth/low/slick/ice`` plus aliases), a dict with a ``level`` or
    ``stage`` key and optional numeric overrides, ``"curriculum"`` for the
    default staged schedule, or an already-resolved ``DomainPlan``.
    """
    if isinstance(level, DomainPlan):
        out = replace(level, play=bool(play))
        return _pin(out) if play else _validate(out)
    if isinstance(level, (list, tuple)):
        if not level or not all(isinstance(entry, (dict, list, tuple)) for entry in level):
            raise ValueError(
                "a stage list must contain (step, level) pairs or dicts with a 'step'"
            )
        table = resolve_stages(level)
        plan = _anchor_plan(float(table[0]["level"]), play=False)
        return _pin(plan) if play else plan
    if isinstance(level, dict):
        spec = dict(level)
        if "level" in spec:
            base = spec.pop("level")
            spec.pop("stage", None)
        elif "stage" in spec:
            base = spec.pop("stage")
        else:
            base = 0.0
        spec.pop("stages", None)
        spec.pop("total_steps", None)
        plan = resolve_plan(base, play=False)
        plan = _override_plan(plan, spec)
    elif isinstance(level, str):
        key = level.strip().lower()
        if key in ("curriculum", "staged", "auto"):
            plan = _anchor_plan(0.0, play=False)
        else:
            key = _ALIASES.get(key, key)
            if key not in _ANCHOR_LEVEL:
                raise ValueError(
                    f"unknown road surface {level!r}; expected one of {STAGE_NAMES}, "
                    "'curriculum', or a float level"
                )
            plan = _anchor_plan(_ANCHOR_LEVEL[key], play=False)
    else:
        value = float(level)
        if not math.isfinite(value):
            raise ValueError(f"level must be finite, got {level!r}")
        plan = _anchor_plan(min(1.0, max(0.0, value)), play=False)
    return _pin(plan) if play else plan


def plan_dict(plan: DomainPlan) -> dict[str, Any]:
    return {
        "level": float(plan.level),
        "stage": plan.stage,
        "friction": [float(v) for v in plan.friction],
        "bearing": [float(v) for v in plan.bearing],
        "vin_sag_v": float(plan.vin_sag_v),
        "vin_drop_gain": [float(v) for v in plan.vin_drop_gain],
        "delay": [int(v) for v in plan.delay],
        "push_mps": [float(v) for v in plan.push_mps],
        "imu_deg": float(plan.imu_deg),
        "encoder_bias": [float(v) for v in plan.encoder_bias],
        "mass_scale": [float(v) for v in plan.mass_scale],
        "play": bool(plan.play),
    }


# ---------------------------------------------------------------------------
# Staged low friction (curriculum)
# ---------------------------------------------------------------------------
def resolve_stages(level: Any = "curriculum", default_total_steps: int = DEFAULT_TOTAL_STEPS) -> list[dict]:
    """Build the step table used by :func:`domain_stage_curriculum`.

    Accepted shapes for ``level['stages']`` (or ``level`` when it is a list)::

        [{"step": 0, "level": 0.0}, {"step": 24000, "level": 0.5}, ...]
        [(0, "grip"), (24000, "low"), ...]
        [{"step": 0.5, "level": "low"}]        # fractions need total_steps

    Each stage may also override ``friction`` / ``bearing`` directly.  Steps are
    ``env.common_step_counter`` values (iterations * num_steps_per_env); the
    returned table is sorted and fully resolved, so the curriculum does not do
    any interpolation at runtime.
    """
    spec = level if isinstance(level, dict) else {}
    raw = spec.get("stages", level if isinstance(level, (list, tuple)) else None)
    if raw is None:
        return _default_stages(default_total_steps)
    if not raw:
        raise ValueError("stages must not be empty")
    total = spec.get("total_steps", default_total_steps)
    total = int(total) if total is not None else default_total_steps
    table: list[dict] = []
    for entry in raw:
        if isinstance(entry, dict):
            if "step" not in entry:
                raise ValueError(f"stage {entry!r} needs a 'step'")
            step = entry["step"]
            stage_level = entry.get("level", entry.get("stage", 0.0))
            extra = {k: entry[k] for k in ("friction", "bearing") if k in entry}
        else:
            seq = tuple(entry)
            if len(seq) != 2:
                raise ValueError(f"stage {entry!r} must be (step, level)")
            step, stage_level = seq
            extra = {}
        if isinstance(step, float) and 0.0 < step < 1.0:
            step = int(round(step * total))
        step = int(step)
        if step < 0:
            raise ValueError(f"stage step must be >= 0, got {step}")
        plan = resolve_plan(stage_level)
        friction = tuple(extra.get("friction", plan.friction))
        bearing = tuple(extra.get("bearing", plan.bearing))
        table.append(
            {
                "step": step,
                "level": float(plan.level),
                "friction": (float(friction[0]), float(friction[1])),
                "bearing": (float(bearing[0]), float(bearing[1])),
            }
        )
    table.sort(key=lambda row: row["step"])
    return table


def _default_stages(total_steps: int) -> list[dict]:
    total = max(int(total_steps), 1)
    table = []
    for name in STAGE_NAMES:
        level = _ANCHOR_LEVEL[name]
        plan = _anchor_plan(level)
        table.append(
            {
                "step": int(round(level * total)),
                "level": level,
                "friction": tuple(plan.friction),
                "bearing": tuple(plan.bearing),
            }
        )
    return table


def domain_stage_curriculum(env, env_ids, stages: list[dict]) -> torch.Tensor:
    """Step-staged low-friction schedule (``CurriculumTermCfg.params``).

    Uses ``env.common_step_counter`` exactly like the reference
    ``wheel_friction_curriculum`` / ``com_range_curriculum``: the live
    EventManager term cfg is mutated (``env.cfg`` is a deep copy at manager
    init, so writing it would be a no-op).  Returns the current level for the
    logger.
    """
    del env_ids  # unused, matches the reference curriculum signature
    current = stages[0]
    for stage in stages:
        if int(env.common_step_counter) >= int(stage["step"]):
            current = stage
    env.event_manager.get_term_cfg("surface_friction").params["friction_range"] = tuple(current["friction"])
    try:
        env.event_manager.get_term_cfg("randomize_wheel_friction").params["ranges"] = tuple(current["bearing"])
    except Exception:  # pragma: no cover - required at apply time, defensive here
        pass
    return torch.tensor([float(current["level"])])


# ---------------------------------------------------------------------------
# Geometry resolution + the actual per-world write
# ---------------------------------------------------------------------------
def _geom_body_name(mj_model, geom_id: int) -> str:
    import mujoco

    body_id = int(mj_model.geom_bodyid[geom_id])
    return mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""


def _geom_name(mj_model, geom_id: int) -> str:
    import mujoco

    return mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""


def resolve_geom_ids(mj_model, expected_wheels: int | None = 4) -> dict:
    """Find the floor geoms and the four tyre collision geoms of the compiled model.

    Fails loudly when either side is empty: a silently empty id list is exactly
    how "domain randomisation that never reaches the contact" happens.
    """
    import mujoco

    plane = int(mujoco.mjtGeom.mjGEOM_PLANE)
    hfield = int(mujoco.mjtGeom.mjGEOM_HFIELD)
    wheel_re = re.compile(WHEEL_BODY_PATTERN, re.IGNORECASE)
    ground_re = re.compile(GROUND_BODY_PATTERN, re.IGNORECASE)
    ankle_re = re.compile(r"(ankle|foot)", re.IGNORECASE)

    def collides(i: int) -> bool:
        return bool(int(mj_model.geom_contype[i]) or int(mj_model.geom_conaffinity[i]))

    # The floor: a plane (current course) or an hfield (Unity terrain later).
    ground = [i for i in range(mj_model.ngeom) if int(mj_model.geom_type[i]) in (plane, hfield)]
    if not ground:
        ground = [i for i in range(mj_model.ngeom) if collides(i) and ground_re.search(_geom_body_name(mj_model, i))]
    # The tyres: collision geoms whose body is tire* / *wheel*; fall back to the
    # ankle subtrees (same semantics as the reference contact sensor).
    wheel = [i for i in range(mj_model.ngeom) if collides(i) and wheel_re.search(_geom_body_name(mj_model, i))]
    if not wheel:
        wheel = [i for i in range(mj_model.ngeom) if collides(i) and ankle_re.search(_geom_body_name(mj_model, i))]
    if not ground:
        raise RuntimeError(
            "domain.surface_friction: no ground geom found (no plane/hfield and no "
            "'terrain|ground|floor|plane' collision body). Refusing to run a friction "
            "randomisation that would never reach a contact."
        )
    if not wheel:
        bodies = sorted({_geom_body_name(mj_model, i) for i in range(mj_model.ngeom) if collides(i)})
        raise RuntimeError(
            "domain.surface_friction: no tyre collision geom found (bodies matching "
            f"r'{WHEEL_BODY_PATTERN}' or the ankle fallback). Collision bodies in this "
            f"model: {bodies}"
        )
    warnings: list[str] = []
    if expected_wheels is not None and len(wheel) != int(expected_wheels):
        warnings.append(
            f"expected {int(expected_wheels)} tyre collision geoms, found {len(wheel)}: "
            f"{[_geom_body_name(mj_model, i) for i in wheel]}"
        )
    return {
        "ground": ground,
        "wheel": wheel,
        "ground_names": [
            f"{_geom_body_name(mj_model, i)}/{_geom_name(mj_model, i)}" for i in ground
        ],
        "wheel_names": [
            f"{_geom_body_name(mj_model, i)}/{_geom_name(mj_model, i)}" for i in wheel
        ],
        "warnings": warnings,
    }


def effective_contact_friction(ground_friction, wheel_friction):
    """MuJoCo's equal-priority mixing rule: element-wise ``max`` of the two geoms.

    Kept as a function because the whole point of this module is that this
    ``max`` must equal the sampled coefficient -- which only happens when both
    sides are written.  Tests use it to demonstrate the one-sided no-op.
    """
    g = torch.as_tensor(ground_friction, dtype=torch.float32)
    w = torch.as_tensor(wheel_friction, dtype=torch.float32)
    if g.ndim==2 and w.ndim==2 and g.shape[1]!=w.shape[1]:
        return torch.maximum(g[:,:,None],w[:,None,:])
    return torch.maximum(g, w)


def write_surface_friction(geom_friction, env_ids, ground_ids, wheel_ids, mu) -> None:
    """Write one combined coefficient per world into BOTH floor and tyres.

    Absolute assignment (never accumulate): the same call can be repeated on
    every reset without the value drifting.  Only the slide component (index 0)
    is touched; torsional and rolling friction keep their XML defaults, which
    are already equal on both sides.
    """
    if not list(ground_ids) or not list(wheel_ids):
        raise ValueError("ground_ids and wheel_ids must both be non-empty")
    device = geom_friction.device
    idx = torch.as_tensor(list(env_ids), dtype=torch.long, device=device).reshape(-1, 1)
    value = torch.as_tensor(mu, dtype=geom_friction.dtype, device=device).reshape(-1, 1)
    if value.shape[0] == 1 and idx.shape[0] != 1:
        value = value.expand(idx.shape[0], 1)
    if value.shape[0] != idx.shape[0]:
        raise ValueError(f"mu has {value.shape[0]} rows, env_ids has {idx.shape[0]}")
    ground = torch.as_tensor(list(ground_ids), dtype=torch.long, device=device)
    wheel = torch.as_tensor(list(wheel_ids), dtype=torch.long, device=device)
    # Identical values on both sides => max(g, w) == the sampled coefficient.
    geom_friction[idx, ground, 0] = value
    geom_friction[idx, wheel, 0] = value


@_requires_model_fields("geom_friction")
def surface_friction(
    env,
    env_ids,
    friction_range: tuple[float, float] = (0.35, 0.55),
    play: bool = False,
    expected_wheels: int | None = 4,
    applied: dict | None = None,
) -> None:
    """Reset event: sample one combined floor+tyre friction per world.

    ``friction_range`` is kept in the live EventTermCfg params so the staged
    curriculum can lower it during training; a range with ``lo == hi`` means
    pinned (evaluation) and produces the same value in every world.
    """
    model = env.sim.model
    geom_friction = model.geom_friction
    ids = getattr(env, "_domain_geom_ids", None)
    if ids is None:
        ids = resolve_geom_ids(env.sim.mj_model, expected_wheels=expected_wheels)
        env._domain_geom_ids = ids
        env._domain_nominal_geom_friction = geom_friction[0].clone()

    if env_ids is None:
        env_ids = torch.arange(int(geom_friction.shape[0]), device=geom_friction.device)
    env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=geom_friction.device).reshape(-1)
    lo, hi = float(friction_range[0]), float(friction_range[1])
    if not (0.0 < lo <= hi <= MU_MAX):
        raise ValueError(f"invalid friction_range {friction_range!r}")
    n = int(env_ids.numel())
    if hi - lo < 1e-12:
        mu = torch.full((n,), lo, dtype=geom_friction.dtype, device=geom_friction.device)
    else:
        mu = torch.rand(n, dtype=geom_friction.dtype, device=geom_friction.device) * (hi - lo) + lo

    write_surface_friction(geom_friction, env_ids.tolist(), ids["ground"], ids["wheel"], mu)

    ledger = getattr(env, "domain_ledger", None)
    if ledger is None:
        ledger = {}
        env.domain_ledger = ledger
    total = int(geom_friction.shape[0])
    friction = ledger.get("friction")
    if friction is None or int(friction.numel()) != total:
        ledger["friction"] = torch.zeros(total, dtype=geom_friction.dtype, device=geom_friction.device)
        friction = ledger["friction"]
    friction[env_ids] = mu
    ledger["ground_ids"] = list(ids["ground"])
    ledger["wheel_ids"] = list(ids["wheel"])
    ledger["ground_names"] = list(ids["ground_names"])
    ledger["wheel_names"] = list(ids["wheel_names"])
    ledger["warnings"] = list(ids.get("warnings", []))
    ledger["friction_range"] = (lo, hi)
    ledger["play"] = bool(play)
    ledger["plan"] = dict(applied or {})
    ledger["level"] = float((applied or {}).get("level", 0.0))
    ledger["calls"] = int(ledger.get("calls", 0)) + 1
    ledger["samples"] = int(ledger.get("samples", 0)) + n


# ---------------------------------------------------------------------------
# apply_domain
# ---------------------------------------------------------------------------
# Events this module reuses.  Missing ones raise: a silently absent DR item is a
# silent schedule change, which this task explicitly forbids.
REQUIRED_EVENTS = (
    "randomize_wheel_friction",
    "randomize_com",
    "randomize_head_com",
    "randomize_mass_inertia",
    "encoder_bias",
    "reset_base",
)
IMU_TERMS = ("base_ang_vel", "projected_gravity")


def _actuator_cfgs(cfg) -> list:
    scene = getattr(cfg, "scene", None)
    entities = getattr(scene, "entities", None)
    if not entities or "robot" not in entities:
        raise TypeError("domain.apply_domain: cfg.scene.entities['robot'] is missing")
    articulation = getattr(entities["robot"], "articulation", None)
    actuators = getattr(articulation, "actuators", None)
    if actuators is None:
        raise TypeError("domain.apply_domain: cfg.scene.entities['robot'].articulation.actuators is missing")
    return list(actuators) if isinstance(actuators, (list, tuple)) else [actuators]


def _as_range(value: Any, default: tuple[float, float]) -> tuple[float, float]:
    try:
        pair = tuple(value)
        if len(pair) == 2:
            return float(pair[0]), float(pair[1])
    except TypeError:
        pass
    return default


def apply_domain(cfg, level: Any = 0.0, play: bool = False, *, event_cfg=None, curriculum_cfg=None):
    """Install the roller domain randomisation on ``cfg`` before ``make_cfg`` returns.

    Parameters
    ----------
    cfg:
        A ``ManagerBasedRlEnvCfg`` (or any object exposing the same ``events``
        dict, ``curriculum`` dict, ``scene.entities['robot'].articulation`` and
        ``observations`` groups).  Mutated in place and returned.
    level:
        Float 0..1, surface name, ``"curriculum"``, or a dict with a level and
        optional ``stages`` / numeric overrides.  See :func:`resolve_plan`.
    play:
        Evaluation/play config: pin the floor friction and bearing drag to a
        single value, remove stochastic pushes, and keep any pin the caller
        already made on voltage/lag (``roller_env`` pins 6.0 V / 4 steps).

    ``event_cfg`` / ``curriculum_cfg`` are injection points for the unit tests
    so the pure config logic can run without mjlab; production calls omit them.
    """
    plan = resolve_plan(level, play=play)
    EventTermCfg = event_cfg if event_cfg is not None else _EventTermCfg
    CurriculumTermCfg = curriculum_cfg if curriculum_cfg is not None else _CurriculumTermCfg
    if EventTermCfg is None:
        raise RuntimeError(
            "domain.apply_domain: mjlab is not importable, cannot build EventTermCfg. "
            "Run inside the microduck_rl venv."
        )

    events = getattr(cfg, "events", None)
    if events is None:
        raise TypeError("domain.apply_domain: cfg has no .events dict")
    required = list(REQUIRED_EVENTS)
    if not play:
        required.append("push_robot")
    missing = [name for name in required if name not in events]
    if missing:
        raise RuntimeError(
            "domain.apply_domain: cfg.events is missing required reference terms "
            f"{missing}; refusing to silently drop domain randomisation. Expected the "
            "roller/swizzle env (microduck_velocity_rollers_env_cfg)."
        )

    observations = getattr(cfg, "observations", None)
    if observations is None or "actor" not in observations:
        raise TypeError("domain.apply_domain: cfg.observations['actor'] is missing")
    actor_terms = observations["actor"].terms
    for name in IMU_TERMS:
        if name not in actor_terms:
            raise RuntimeError(f"domain.apply_domain: actor observation term {name!r} is missing")
        func_name = getattr(getattr(actor_terms[name], "func", None), "__name__", "")
        if "imu_misaligned" not in func_name:
            raise RuntimeError(
                f"domain.apply_domain: actor term {name!r} is {func_name!r}, not the "
                "IMU-misaligned version; refusing to pretend the IMU is randomised"
            )
    if "joint_pos" not in actor_terms:
        raise RuntimeError("domain.apply_domain: actor observation term 'joint_pos' is missing")

    stages = resolve_stages(level) if _has_stages(level) else None
    if stages is not None and not play:
        # The first episode must already see the first stage, not the level-0
        # default: the curriculum only runs after the env is constructed.
        first = stages[0]
        plan = _validate(
            replace(
                plan,
                level=float(first["level"]),
                stage=_stage_for(float(first["level"])),
                friction=tuple(float(v) for v in first["friction"]),
                bearing=tuple(float(v) for v in first["bearing"]),
            )
        )

    # --- actuators: envelope-respecting voltage/lag -----------------------
    # Re-applying the module must not sag the voltage twice, so the band is
    # always recomputed from the NOMINAL snapshot captured on the first call
    # (stored inside the surface event params), never from the current value.
    prior_applied = None
    existing = events.get("surface_friction")
    if existing is not None:
        prior_applied = (getattr(existing, "params", None) or {}).get("applied")
    prior_rated = (prior_applied or {}).get("rated") or [] if isinstance(prior_applied, dict) else []
    actuator_applied: list[dict] = []
    rated: list[dict] = []
    for index, actuator in enumerate(_actuator_cfgs(cfg)):
        current_vin = _as_range(getattr(actuator, "vin_range", None), (VIN_FLOOR, VIN_HI_CAP))
        vin_min = float(getattr(actuator, "vin_min", VIN_FLOOR))
        current_delay = (
            int(getattr(actuator, "delay_min_lag", 2)),
            int(getattr(actuator, "delay_max_lag", int(getattr(actuator, "delay_min_lag", 2)))),
        )
        prior_row = prior_rated[index] if (
            index < len(prior_rated) and isinstance(prior_rated[index], dict)
        ) else {}
        nominal_vin = _as_range(
            (prior_row.get("vin_lo"), prior_row.get("vin_hi"))
            if prior_row.get("vin_lo") is not None and prior_row.get("vin_hi") is not None
            else None,
            current_vin,
        )
        nominal_delay = tuple(int(v) for v in prior_row["delay"]) if prior_row.get("delay") else current_delay
        rated.append(
            {
                "index": index,
                "vin_lo": nominal_vin[0],
                "vin_hi": nominal_vin[1],
                "vin_min": vin_min,
                "delay": nominal_delay,
                "kp_fw": float(getattr(actuator, "kp_fw", 0.0)),
            }
        )

        pinned_vin = abs(current_vin[1] - current_vin[0]) < 1e-9
        if play and pinned_vin:
            new_vin = current_vin              # respect roller_env's play pin
        else:
            floor = min(max(VIN_FLOOR, vin_min), nominal_vin[1])
            lo = max(floor, nominal_vin[0] - plan.vin_sag_v)
            hi = min(nominal_vin[1], VIN_HI_CAP)   # never raise the configured upper bound
            if play:
                lo = hi = min(max(_mid(lo, hi), floor), VIN_HI_CAP)
            new_vin = (lo, hi)
        if hasattr(actuator, "vin_range"):
            actuator.vin_range = tuple(new_vin)

        if hasattr(actuator, "vin_drop_gain_range"):
            actuator.vin_drop_gain_range = (0.0, max(plan.vin_drop_gain[1], 0.0))

        pinned_delay = current_delay[0] == current_delay[1]
        if play and pinned_delay:
            new_delay = current_delay
        else:
            new_lo = max(DELAY_FLOOR, min(nominal_delay[0], plan.delay[0]))
            new_hi = min(DELAY_CAP, max(nominal_delay[1], plan.delay[1]))
            if play:
                mid = int(round(_mid(new_lo, new_hi)))
                new_lo = new_hi = mid
            new_delay = (new_lo, new_hi)
        if hasattr(actuator, "delay_min_lag"):
            actuator.delay_min_lag = int(new_delay[0])
        if hasattr(actuator, "delay_max_lag"):
            actuator.delay_max_lag = int(new_delay[1])

        actuator_applied.append(
            {
                "index": index,
                "vin_range": list(new_vin) if hasattr(actuator, "vin_range") else None,
                "delay": [int(new_delay[0]), int(new_delay[1])],
                "pinned": bool(play and (pinned_vin or pinned_delay)),
            }
        )

    # --- reuse and re-band the existing reference DR events ---------------
    wheel = events["randomize_wheel_friction"]
    wheel.params["ranges"] = tuple(float(v) for v in plan.bearing)
    wheel.params["operation"] = "abs"      # absolute write: cannot accumulate per reset

    mass = events["randomize_mass_inertia"]
    mlo, mhi = plan.mass_scale
    mass.params["alpha_range"] = (math.log(mlo) / 2.0, math.log(mhi) / 2.0)

    com = events["randomize_com"].params.get("ranges", (-0.003, 0.003))
    head_com = events["randomize_head_com"].params.get("ranges", (-0.003, 0.003))
    # CoM is left to its reference per-episode draw + curriculum; only recorded.

    bias = float(plan.encoder_bias[1])
    events["encoder_bias"].params["bias_range"] = (-bias, bias)
    actor_terms["joint_pos"].params["biased"] = True

    for name in IMU_TERMS:
        actor_terms[name].params["max_angle_deg"] = float(plan.imu_deg)

    if play:
        events.pop("push_robot", None)
        push = None
    else:
        amp = float(plan.push_mps[1])
        events["push_robot"].params["velocity_range"] = {"x": (-amp, amp), "y": (-amp, amp)}
        push = (-amp, amp)

    # --- the new ground+tyre event, with everything the verifier needs ----
    applied: dict[str, Any] = {
        "level": float(plan.level),
        "stage": plan.stage,
        "play": bool(play),
        "friction_range": [float(v) for v in plan.friction],
        "bearing_range": [float(v) for v in plan.bearing],
        "encoder_bias": [float(v) for v in plan.encoder_bias],
        "imu_deg": float(plan.imu_deg),
        "mass_scale": [float(v) for v in plan.mass_scale],
        "push_mps": None if push is None else [float(push[0]), float(push[1])],
        "com_ranges": [float(v) for v in com],
        "head_com_ranges": [float(v) for v in head_com],
        "actuators": actuator_applied,
        "rated": rated,
        "curriculum": stages,
        "plan": plan_dict(plan),
    }
    events["surface_friction"] = EventTermCfg(
        func=surface_friction,
        mode="reset",
        params={
            "friction_range": tuple(float(v) for v in plan.friction),
            "play": bool(play),
            "expected_wheels": 4,
            "applied": applied,
        },
    )

    # --- staged low friction ---------------------------------------------
    if stages is not None and not play:
        if CurriculumTermCfg is None:
            raise RuntimeError("domain.apply_domain: mjlab CurriculumTermCfg unavailable")
        curriculum = getattr(cfg, "curriculum", None)
        if curriculum is None:
            raise TypeError("domain.apply_domain: cfg has no .curriculum dict")
        curriculum["domain_surface_stage"] = CurriculumTermCfg(
            func=domain_stage_curriculum, params={"stages": stages}
        )
    return cfg


def _has_stages(level: Any) -> bool:
    if isinstance(level, str) and level.strip().lower() in ("curriculum", "staged", "auto"):
        return True
    if isinstance(level, dict):
        return bool(level.get("stages"))
    if isinstance(level, (list, tuple)):
        return bool(level) and all(isinstance(entry, (dict, list, tuple)) for entry in level)
    return False


# ---------------------------------------------------------------------------
# Per-environment verification
# ---------------------------------------------------------------------------
def _finish(check, failures, warnings, report: dict, strict: bool) -> dict:
    report["ok"] = not failures
    report["checks"] = check
    report["failures"] = failures
    report["warnings"] = warnings
    if strict and failures:
        raise AssertionError("domain verification failed: " + "; ".join(failures))
    return report


def verify_domain(env, expected: Any = None, strict: bool = True, atol: float = 1e-6) -> dict:
    """Read the simulator back and prove the sampling really took effect.

    Call after ``apply_domain`` and at least one ``env.reset()``.  Returns a
    JSON-able report (per-world values included) and raises ``AssertionError``
    when ``strict`` and a core check fails -- a lagging or one-sided write
    cannot pass as "randomised".
    """
    checks: list[dict] = []
    failures: list[str] = []
    warnings: list[str] = []

    def check(name: str, ok: bool, detail: Any) -> bool:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")
        return bool(ok)

    ledger = getattr(env, "domain_ledger", None)
    if not ledger or "friction" not in ledger:
        check(
            "sampled",
            False,
            "no domain ledger: call apply_domain(cfg, ...) before building the env and "
            "env.reset() before verify_domain()",
        )
        return _finish(checks, failures, warnings, {"per_env": {}}, strict)

    model = env.sim.model
    geom_friction = model.geom_friction
    ground_ids = list(ledger.get("ground_ids") or [])
    wheel_ids = list(ledger.get("wheel_ids") or [])
    mu = ledger["friction"].float()
    n = int(mu.numel())

    check("geom_ids", bool(ground_ids) and bool(wheel_ids), {
        "ground": ledger.get("ground_names"),
        "wheel": ledger.get("wheel_names"),
    })
    if not ground_ids or not wheel_ids:
        return _finish(checks, failures, warnings, {"per_env": {}}, strict)

    ground = geom_friction[:, ground_ids, 0].float()
    wheel = geom_friction[:, wheel_ids, 0].float()

    spread_ground = float((ground.max(dim=1).values - ground.min(dim=1).values).abs().max())
    spread_wheel = float((wheel.max(dim=1).values - wheel.min(dim=1).values).abs().max())
    check("ground_written_consistently", spread_ground <= atol, f"max spread {spread_ground:.3e}")
    check("tyre_written_consistently", spread_wheel <= atol, f"max spread {spread_wheel:.3e}")

    both = (ground.max(dim=1).values - mu).abs().max() <= atol and \
           (wheel.max(dim=1).values - mu).abs().max() <= atol and \
           (ground.min(dim=1).values - mu).abs().max() <= atol and \
           (wheel.min(dim=1).values - mu).abs().max() <= atol
    check(
        "both_sides_equal_to_sample",
        bool(both),
        f"ground {float(ground.min()):.4f}..{float(ground.max()):.4f}, "
        f"tyre {float(wheel.min()):.4f}..{float(wheel.max()):.4f}, ledger {float(mu.min()):.4f}..{float(mu.max()):.4f}",
    )

    # What MuJoCo will actually use for every tyre/floor contact: max(g, w).
    # Using the maxima (not the minima) is deliberate: a one-sided write that
    # leaves the other side at the XML default of 1.0 must be caught here.
    effective = torch.maximum(ground.max(dim=1).values, wheel.max(dim=1).values)
    check(
        "max_mixing_effective",
        float((effective - mu).abs().max()) <= atol,
        f"effective {float(effective.min()):.4f}..{float(effective.max()):.4f} vs sampled "
        f"{float(mu.min()):.4f}..{float(mu.max()):.4f} (one-sided writes would show max=1.0)",
    )

    friction_range = tuple(ledger.get("friction_range") or (0.0, 1.0))
    term = None
    try:
        term = env.event_manager.get_term_cfg("surface_friction")
        friction_range = tuple(float(v) for v in term.params.get("friction_range", friction_range))
    except Exception as exc:  # pragma: no cover - fake env in tests has no manager
        warnings.append(f"event_manager lookup failed ({type(exc).__name__}); using ledger range")
    check(
        "friction_in_range",
        bool(float(mu.min()) >= friction_range[0] - atol and float(mu.max()) <= friction_range[1] + atol),
        f"sampled {float(mu.min()):.4f}..{float(mu.max()):.4f} within {friction_range}",
    )

    unique = int(torch.unique(mu.round(decimals=6)).numel())
    pinned = bool(ledger.get("play")) or (friction_range[1] - friction_range[0] <= 1e-12)
    check(
        "per_env_spread",
        (unique == 1) if pinned else (unique >= min(n, 2)),
        f"{unique} distinct values over {n} worlds, pinned={pinned}",
    )

    # --- wheel-bearing drag: per-env/per-wheel samples in the sim ----------
    bearing_range = None
    try:
        bearing_range = tuple(
            float(v) for v in env.event_manager.get_term_cfg("randomize_wheel_friction").params["ranges"]
        )
    except Exception:
        plan = ledger.get("plan") or {}
        if plan.get("bearing_range"):
            bearing_range = tuple(float(v) for v in plan["bearing_range"])
    wheel_dofs: list[int] = []
    try:
        import mujoco

        mj_model = env.sim.mj_model
        for joint_id in range(mj_model.njnt):
            name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
            if re.search(PASSIVE_WHEEL_JOINT, name):
                wheel_dofs.append(int(mj_model.jnt_dofadr[joint_id]))
    except Exception as exc:  # pragma: no cover
        warnings.append(f"wheel joint lookup failed ({type(exc).__name__}: {exc})")
    if wheel_dofs and bearing_range is not None:
        dof = model.dof_frictionloss[:, wheel_dofs].float()
        lo, hi = bearing_range
        check(
            "bearing_in_range",
            bool(float(dof.min()) >= lo - atol and float(dof.max()) <= hi + atol),
            f"dof_frictionloss {float(dof.min()):.6f}..{float(dof.max()):.6f} within ({lo:.6f}, {hi:.6f}) "
            f"over {dof.shape[0]} worlds x {dof.shape[1]} wheels",
        )
        n_unique = int(torch.unique(dof.round(decimals=9)).numel())
        check(
            "bearing_per_wheel_spread",
            (n_unique == 1) if (hi - lo <= 1e-12) else (n_unique >= 2),
            f"{n_unique} distinct bearing samples (pinned={hi - lo <= 1e-12})",
        )
    else:
        warnings.append("bearing drag skipped: wheel joints or ranges unavailable")

    # --- actuator envelope ------------------------------------------------
    plan = ledger.get("plan") or {}
    actuator_rows = plan.get("actuators") or []
    rated_rows = plan.get("rated") or []
    for row in actuator_rows:
        index = row.get("index")
        vin = row.get("vin_range")
        if vin:
            check(
                f"vin_envelope[{index}]",
                float(vin[0]) >= VIN_FLOOR - 1e-9 and float(vin[1]) <= VIN_HI_CAP + 1e-9 and float(vin[0]) <= float(vin[1]),
                f"vin_range={vin} within floor {VIN_FLOOR} and cap {VIN_HI_CAP}",
            )
        delay = row.get("delay")
        if delay:
            check(
                f"delay_envelope[{index}]",
                DELAY_FLOOR <= int(delay[0]) <= int(delay[1]) <= DELAY_CAP,
                f"lag {delay} physics steps within [{DELAY_FLOOR}, {DELAY_CAP}]",
            )
    if actuator_rows and rated_rows:
        try:
            live = list(env.scene["robot"].actuators)
        except Exception:
            live = []
        for rated_row, live_actuator in zip(rated_rows, live):
            live_cfg = getattr(live_actuator, "cfg", live_actuator)
            live_vin = _as_range(getattr(live_cfg, "vin_range", None), (float("nan"), float("nan")))
            if rated_row.get("vin_hi") is not None and math.isfinite(live_vin[1]):
                check(
                    f"rated_vin_hi[{rated_row.get('index')}]",
                    live_vin[1] <= float(rated_row["vin_hi"]) + 1e-9,
                    f"live upper {live_vin[1]} <= configured upper {rated_row['vin_hi']}",
                )
    if not actuator_rows:
        warnings.append("actuator envelope not recorded in the ledger")

    # --- pushes and mode ------------------------------------------------
    def _has_event(name: str) -> bool:
        try:
            env.event_manager.get_term_cfg(name)
            return True
        except Exception:
            return False

    has_push = _has_event("push_robot")
    if ledger.get("play"):
        check("push_removed_in_play", not has_push, "push_robot must be absent in play")
        check("surface_pinned_in_play", unique == 1, f"{unique} distinct friction values")
    else:
        check("push_present_in_train", has_push, "push_robot must be present while training")

    if expected is not None:
        want = resolve_plan(expected)
        have = float(ledger.get("level", float("nan")))
        check("expected_level", abs(want.level - have) <= 1e-9, f"ledger level {have} vs expected {want.level}")

    # --- optional config echoes ----------------------------------------
    try:
        bias_range = tuple(env.event_manager.get_term_cfg("encoder_bias").params["bias_range"])
        want_bias = plan.get("encoder_bias")
        if want_bias:
            check(
                "encoder_bias_applied",
                abs(abs(bias_range[1]) - float(want_bias[1])) <= 1e-9,
                f"bias_range {bias_range} vs plan {want_bias}",
            )
    except Exception:
        warnings.append("encoder bias echo skipped")

    per_env = {
        "friction": [float(v) for v in mu.tolist()],
        "effective_mu": [float(v) for v in effective.tolist()],
        "bearing": None,
    }
    if wheel_dofs:
        dof = model.dof_frictionloss[:, wheel_dofs].float()
        per_env["bearing"] = [[float(v) for v in row] for row in dof.tolist()]

    report = {
        "level": float(ledger.get("level", float("nan"))),
        "play": bool(ledger.get("play", False)),
        "stage": (plan.get("stage") if isinstance(plan, dict) else None),
        "friction_range": [float(v) for v in friction_range],
        "worlds": n,
        "per_env": per_env,
    }
    return _finish(checks, failures, warnings, report, strict)
