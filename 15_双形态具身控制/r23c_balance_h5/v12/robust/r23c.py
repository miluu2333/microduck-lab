"""Use the project assembly and its fitted BAM file in the same MJLab terrain generator.

There is no invented backlash hinge or mouth output in this model. Map sensors to
the actual R23C collision shapes rather than the manufacturer's servo mesh names.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256

import mujoco as mj
import numpy as np

from .base import AXES, ROOT

MODEL = ROOT / "model"
MOTOR = MODEL / "1910_m6.json"
XML = MODEL / "robot.xml"
BODY_HEAD = ("neck", "neck_pitch", "yaw_roll_motion", "jaw_soft")


def signature():
    return {f.name: sha256(f.read_bytes()).hexdigest() for f in (XML, MOTOR)}


def robot_spec():
    spec = mj.MjSpec.from_file(str(XML))
    spec.compiler.usethread = False
    return spec


def collision_spec():
    """Drop invisible-to-physics geometry for offline recording in a fresh in-memory spec.

    The R23C inertias are explicit. The checker still compares this compiled model
    against the unmodified assembly, including every collision and joint.
    """
    return without_visuals(robot_spec())


def without_visuals(spec, *, keep_indices=False):
    for geom in list(spec.geoms):
        if geom.group == 2 and not (geom.contype or geom.conaffinity):
            if keep_indices:
                # Preserve geom IDs for legacy full-scene state fingerprints.
                # These geometry slots have zero collision bits and no inertia.
                geom.type = mj.mjtGeom.mjGEOM_SPHERE
                geom.meshname = ""
                geom.size[:] = [0.0001, 0.0, 0.0]
            else:
                spec.delete(geom)
    required = {geom.meshname for geom in spec.geoms}
    for mesh in list(spec.meshes):
        if mesh.name not in required:
            spec.delete(mesh)
    return spec


def replay_model():
    """Native, non-rendering recorder. Bodies and colliders retain the exact source IDs."""
    spec = mj.MjSpec.from_file(str(MODEL / "scene.xml"))
    spec.compiler.usethread = False
    return without_visuals(spec, keep_indices=True).compile()


def finish_spec(spec):
    from .scene import contact_setup

    contact_setup(spec)
    # BAM turns off forcerange in edit_spec. The native R23C model has a
    # mechanical torque limit at every joint. Reapply the original numbers.
    source = robot_spec()
    limits = {a.name: tuple(a.forcerange) for a in source.actuators}
    for a in spec.actuators:
        name = a.name.rsplit("/", 1)[-1]
        a.forcerange = limits.pop(name)
        a.forcelimited = 1
    if limits:
        raise ValueError("R23C actuators missing")
    for g in spec.body("terrain").geoms:
        if g.contype or g.conaffinity:
            g.contype = 1
            g.conaffinity = 0


def install(cfg, *, light=False):
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from mjlab_microduck.actuator.friction_dr_bam import FrictionDRBamActuatorCfg
    from mjlab_microduck.robot.microduck_constants import HOME_FRAME

    build = json.loads((MODEL / "build.json").read_text(encoding="utf-8-sig"))
    if signature()[MOTOR.name] != build["servo"]:
        raise ValueError("R23C actuator file differs from the assembly")
    # These are simulation supply/gain estimates, never hardware commands.
    actuator = FrictionDRBamActuatorCfg(
        json_path=str(MOTOR),
        target_names_expr=AXES,
        kp_fw=5.0,
        vin_range=(6.9, 7.5),
        vin_drop_resistance_range=(0.09, 0.11),
        vin_min=6.8,
        delay_min_lag=0,
        delay_max_lag=3,
    )
    cfg.scene.entities = {
        "robot": EntityCfg(
            spec_fn=collision_spec if light else robot_spec,
            init_state=deepcopy(HOME_FRAME),
            articulation=EntityArticulationInfoCfg(
                actuators=(actuator,), soft_joint_pos_limit_factor=0.9
            ),
        )
    }
    cfg.scene.spec_fn = finish_spec
    # In this assembly bearing_roll is a right hip, not part of the neck.
    target = cfg.events["randomize_head_com"].params
    target["asset_cfg"] = replace(target["asset_cfg"], body_names=BODY_HEAD)
    # Keep the upstream sensor keys. Broaden the servo contact check so that
    # leaning on a leg shell cannot count as balancing on a foot.
    legs = []
    source = robot_spec()
    for g in source.geoms:
        if (
            (g.contype or g.conaffinity)
            and g.parent.name not in ("trunk_base", *BODY_HEAD)
            and not g.name.endswith("_foot_collision")
        ):
            legs.append(g.name)
    if not legs:
        raise ValueError("missing R23C leg contacts")
    patterns = {
        "head_ground_contact": "^(" + "|".join(BODY_HEAD) + ")$",
        "servo_ground_contact": "^(" + "|".join(legs) + ")$",
    }
    cfg.scene.sensors = tuple(
        replace(s, primary=replace(s.primary, pattern=patterns[s.name])) if s.name in patterns else s
        for s in cfg.scene.sensors
    )
    return cfg


def verify_model(m, *, light=False):
    """Compare by names, ignoring the terrain body and extra MJLab sensor objects."""
    reference = MODEL / "scene.xml"
    if light:
        spec = mj.MjSpec.from_file(str(reference))
        spec.compiler.usethread = False
        ref = without_visuals(spec).compile()
    else:
        ref = mj.MjModel.from_xml_path(str(reference))
    if m.nu != ref.nu or m.nq != ref.nq or m.nv != ref.nv or m.nu != 14:
        raise ValueError("R23C joint count changed")

    def names(model, kind, n):
        return {getattr(model, kind)(i).name.rsplit("/", 1)[-1]: i for i in range(n)}

    def match(kind, fields, subset):
        n = getattr(m, "n" + kind)
        rnames = names(m, kind, n)
        refindices = np.asarray(list(subset), dtype=int)
        indices = [rnames[getattr(ref, kind)(i).name] for i in refindices]
        for field in fields.split():
            a = getattr(m, field)[indices]
            b = getattr(ref, field)[refindices]
            np.testing.assert_allclose(a, b, atol=1.0e-7, rtol=1.0e-7, err_msg=field)
        return indices

    bodies = match(
        "body", "body_mass body_ipos body_inertia body_iquat body_pos body_quat", range(1, ref.nbody)
    )
    joints = names(m, "joint", m.njnt)
    for j in AXES:
        np.testing.assert_allclose(m.jnt_axis[joints[j]], ref.jnt_axis[ref.joint(j).id], atol=1.0e-7)
        np.testing.assert_allclose(m.jnt_range[joints[j]], ref.jnt_range[ref.joint(j).id], atol=1.0e-7)
    np.testing.assert_allclose(m.dof_armature[6:], ref.dof_armature[6:], atol=1.0e-7)
    np.testing.assert_allclose(m.actuator_forcerange, ref.actuator_forcerange, atol=1.0e-7)
    assert m.actuator_forcelimited.all()
    geoms = match(
        "geom",
        "geom_pos geom_size geom_quat geom_contype geom_conaffinity geom_priority geom_friction",
        [i for i in range(1, ref.ngeom) if ref.geom_contype[i] or ref.geom_conaffinity[i]],
    )
    return {
        "hashes": signature(),
        "bodies": len(bodies),
        "contacts": len(geoms),
        "axes": len(AXES),
        "nominal_g": float(m.body_mass[bodies].sum() * 1000),
        "torque_limits_Nm": m.actuator_forcerange[0].tolist(),
    }


def screen_joints(surface, q, plan, spread):
    """Resample only internally intersecting articulated starts.

    All paired arms receive the same correction. No success or terrain feedback
    is used. Falling, off-centre and upside-down cases stay in the test.
    """
    m, d = surface.model, surface.data
    ids = m.actuator_trnid[:, 0]
    adr = m.jnt_qposadr[ids]
    limits = m.jnt_range[ids]
    mid = limits.mean(1)
    half = spread * np.diff(limits, axis=1)[:, 0] / 2
    for i, row in enumerate(q):
        rng = np.random.default_rng([plan.seed, i, 2341])
        for attempt in range(100):
            d.qpos[:] = row
            d.qpos[2] = 1.5
            mj.mj_forward(m, d)
            if not any(
                c.dist < -0.0002 and surface.terrain_body not in m.geom_bodyid[c.geom] for c in d.contact
            ):
                break
            if plan.task != "rise" or not plan.random_joints[i]:
                raise ValueError(f"R23C preset self-intersects in slot {i}")
            row[adr] = mid + half * rng.uniform(-1.0, 1.0, len(adr))
        else:
            raise ValueError(f"no collision-free angles for slot {i}")
        surface.stats[i]["joint_resamples"] = attempt
