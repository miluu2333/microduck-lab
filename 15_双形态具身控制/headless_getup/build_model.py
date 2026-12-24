"""Build the ten-axis, headless HD1910 MicroDuck MJCF used by get-up training.

Geometry and collision geoms come from the upstream full-collision model.
The four neck/head joints, its actuators and its contact exclusion are removed.
The trunk inertia uses the R6 assumption resolved in ``legs_only/retrain``:
3S battery, boards at the "top 110" candidate, old 100 g battery and old 62 g
rear MaixCAM parts removed, screen bezel absent.

The actual R6 rear bracket ``3S-Flat-R6/CAD/Flat.stl`` and battery
``Visual/Pack.stl`` are added as mesh geoms (visual = source mesh, collision =
MuJoCo convex mesh).  The battery uses the 147 g nominal datasheet mass.  The
backplate has no measured printed weight, so it is estimated from its closed
CAD volume at solid PLA (1.24 g/cm^3); R6's four M3 brass posts, rear screws,
hex nuts and outer washers are added from their CAD volumes at brass/steel
density.  These are still estimates until the printed part and battery are
weighed.  Training randomises trunk mass, inertia and CoM around them.

Run with the GPU environment Python (it has Mujoco 4.0.1 and trimesh):
    07_本地仿真/GPU_3070/quiet3070.cmd -B headless_getup/build_model.py
"""

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAINING = ROOT / "12_复刻参考/microduck-replica/software/training"
UPSTREAM = ROOT / "01_官方仓库/microduck_rl/src/mjlab_microduck/robot/microduck"
SOURCE_XML = UPSTREAM / "robot_allcollisions.xml"
TARGET_XML = TRAINING / "src/mjlab_microduck/robot/microduck/robot_headless_allcollisions.xml"
CAD = ROOT / "07_本地仿真/maixcam_training/cad_geometry.json"
MAIXCAM_XML = ROOT / "07_本地仿真/maixcam_training/microduck_maixcam.xml"
R6_DIR = ROOT / "06_MaixCAM/hardware/背部装配-FreeCAD/FT-20261216/3S-Flat-R6"
R6_MESH_SRC = {
    "r6_backplate": R6_DIR / "CAD/Flat.stl",
    "r6_battery": R6_DIR / "Visual/Pack.stl",
}
# MuJoCo's compiler meshdir for this XML is "assets"; mesh file names below
# are resolved under assets/.
R6_MESH_DST = TRAINING / "src/mjlab_microduck/robot/microduck/assets/r6_meshes"
R6_CAD_Z_OFFSET_M = 0.120
R6_PLASTIC_DENSITY = 1240.0  # kg/m^3, solid PLA upper-bound for printed plate
R6_BATTERY_NOMINAL_MASS = 0.147
_R6_HARDWARE = [
    ("r6_post", "Visual/Post{side}{i}.stl", 8500.0, "M3 brass hex standoff"),
    ("r6_screw_rear", "Visual/ScrewRear{side}{i}.stl", 7850.0, "M3 steel rear screw"),
    ("r6_nut_body", "Visual/NutBody{side}{i}.stl", 7850.0, "M3 steel hex nut"),
    ("r6_outer_washer", "Visual/OuterWasher{side}{i}.stl", 7850.0, "M3 steel washer"),
]
REPORT = HERE / "model_build.json"

HEAD_JOINTS = {"neck_pitch", "head_pitch", "head_yaw", "head_roll"}
LEG_JOINTS = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]
HOME14 = np.array(
    [0.0, -0.0873, -0.4579, -0.0049, 0.4530,
     0.3491, 0.3491, 0.0, 0.0,
     0.0, 0.0873, 0.4579, 0.0049, -0.4530],
    dtype=np.float64,
)
HOME10 = np.r_[HOME14[:5], HOME14[9:]].tolist()

# Current R6 estimate: (-51.3, 5, 'V', -55, 110, 'T', 0) in the retrain sweep.
R6_LAYOUT = (-51.3, 5.0, "V", -55.0, 110.0, "T", 0)
OLD_BATTERY_MASS_KG = 0.100
OLD_BATTERY_CENTER_MM = np.array([-35.95, 0.0, -3.85])
OLD_BATTERY_SIZE_MM = np.array([21.76, 38.61, 71.05])


def _shift(mass: float, displacement: np.ndarray) -> np.ndarray:
    return mass * (np.dot(displacement, displacement) * np.eye(3) - np.outer(displacement, displacement))


def _box_tensor(mass: float, dimensions_m: np.ndarray) -> np.ndarray:
    x, y, z = dimensions_m ** 2
    return np.diag([y + z, x + z, x + y]) * mass / 12.0


def _mesh_part(path: Path, density: float | None = None, mass: float | None = None) -> dict:
    """Volume mass properties in SI units; source mesh vertices are in mm."""
    mesh = trimesh.load(str(path), force="mesh")
    if not mesh.is_watertight:
        raise ValueError(f"mesh is not watertight: {path}")
    if mesh.volume < 0:
        mesh.invert()
    volume_m3 = float(mesh.volume) * 1e-9
    if mass is None:
        assert density is not None
        mass = volume_m3 * density
    else:
        density = mass / volume_m3
    # Pack/Pack and Flat STL coordinates are in CAD millimetres with the trunk
    # origin at CAD z=120 mm.  Return the centre in the trunk frame (metres).
    com = np.asarray(mesh.centroid, dtype=float) * 0.001
    com[2] -= R6_CAD_Z_OFFSET_M
    # trimesh moment_inertia is about the mesh centroid with density one in
    # the mesh's own units (mm^5); scale to kg m^2.
    inertia = np.asarray(mesh.moment_inertia, dtype=float) * density * 1e-15
    return {
        "mass": float(mass), "com": com, "inertia": inertia,
        "volume_cm3": float(mesh.volume) / 1000.0, "density": float(density),
        "source": str(path.relative_to(ROOT)),
    }


def _r6_trunk() -> tuple[float, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Return mass, CoM (m), principal inertia (kg m^2), quat for R6 trunk."""
    shapes = json.loads(CAD.read_text(encoding="utf-8"))["shapes"]
    rear_g = {
        "MainPCB": 15.0, "DisplayBezel": 14.0, "ExtensionPCB": 17.0,
        "FanEnvelope": 5.0, "FanBar1": 0.5, "FanBar2": 0.5,
        "Spacer1": 1.25, "Spacer2": 1.25, "Spacer3": 1.25, "Spacer4": 1.25,
        "ConnectorEnvelopes": 5.0,
    }
    parts = [
        (g / 1000.0, np.asarray(shapes[k]["center_mm"], dtype=float) - [0, 0, 120],
         np.asarray(shapes[k]["size_mm"], dtype=float))
        for k, g in rear_g.items()
    ]
    if abs(sum(g for g, _, _ in parts) - 0.062) > 1e-9:
        raise ValueError("legacy rear assembly mass changed")

    _, _, _, px, pz, mode, bezel = R6_LAYOUT
    ex = px + 24.16
    new = [
        (0.015, np.array([px, 0.0, pz]), np.array([1.2, 46.1, 62.62])),
        (0.017, np.array([ex, 0.0, pz]), np.array([1.6, 46.1, 62.62])),
        (0.005, np.array([ex + 5, 9.58, pz]), np.array([6, 15, 15])),
        (0.005, np.array([ex - 1, -5, pz]), np.array([18, 46, 62])),
        (0.001, np.array([ex + 1.4, 9.58, pz]), np.array([1.2, 15, 15])),
    ]
    for y in (-20.54, 20.54):
        for z in (-28.24, 28.24):
            new.append((0.00125, np.array([(px + ex) / 2, y, pz + z]), np.array([22, 5, 5])))
    if bezel:
        new.append((0.014, np.array([px - 4, 0.0, pz]), np.array([2, 41, 54])))
    top = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    rot = {"B": np.eye(3), "F": np.diag([-1.0, -1.0, 1.0]), "T": top}[mode]
    board = np.array([px, 0.0, pz])
    new = [
        (g, np.array(pos) if i == 0 else board + rot @ (np.array(pos) - board),
         np.array(size) if i == 0 else np.abs(rot) @ np.array(size))
        for i, (g, pos, size) in enumerate(new)
    ]

    base = mujoco.MjModel.from_xml_path(str(MAIXCAM_XML))
    data = mujoco.MjData(base)
    mujoco.mj_forward(base, data)
    bid = base.body("trunk_base").id
    mass = float(np.asarray(base.body_mass[bid]).ravel()[0])
    com = np.asarray(base.body_ipos[bid], dtype=float).copy()
    r = np.empty(9)
    mujoco.mju_quat2Mat(r, np.asarray(base.body_iquat[bid], dtype=float))
    r = r.reshape(3, 3)
    inertia = r @ np.diag(np.asarray(base.body_inertia[bid], dtype=float).ravel()) @ r.T
    diff = new + [(-g, x, size) for g, x, size in parts]
    diff += [(-OLD_BATTERY_MASS_KG, OLD_BATTERY_CENTER_MM, OLD_BATTERY_SIZE_MM)]
    # Real R6 add-ons, not lumped boxes: rear bracket, battery, and the four
    # M3 fastener sets.  Battery mass is the documented nominal 147 g; the
    # printed bracket has no measured weight and uses solid-PLA CAD volume.
    extras: list[dict] = []
    battery = _mesh_part(R6_MESH_SRC["r6_battery"], mass=R6_BATTERY_NOMINAL_MASS)
    battery.update({
        "name": "r6_battery",
        "note": "CODDAR 3S 1800 mAh nominal 147 g (datasheet, not weighed); Pack.stl geometry",
    })
    extras.append(battery)
    plate = _mesh_part(R6_MESH_SRC["r6_backplate"], density=R6_PLASTIC_DENSITY)
    plate.update({
        "name": "r6_backplate",
        "note": "R6 Flat.stl closed volume at solid PLA 1.24 g/cm^3; printed infill weight not yet measured",
    })
    extras.append(plate)
    for prefix, template, density, note in _R6_HARDWARE:
        for side in ("L", "R"):
            for idx in (1, 2):
                part = _mesh_part(R6_DIR / template.format(side=side, i=idx), density=density)
                part.update({"name": f"{prefix}_{side}{idx}", "note": note})
                extras.append(part)

    total = mass + sum(g for g, _, _ in diff) + sum(p["mass"] for p in extras)
    center = (
        mass * com
        + sum(g * x * 0.001 for g, x, _ in diff)
        + sum(p["mass"] * p["com"] for p in extras)
    ) / total
    tensor = inertia + _shift(mass, com - center)
    for g, x, size in diff:
        tensor += _box_tensor(g, size * 0.001) + _shift(g, x * 0.001 - center)
    for part in extras:
        tensor += part["inertia"] + _shift(part["mass"], part["com"] - center)
    values, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1.0
    if not (values[0] > 0 and values[2] < values[0] + values[1]):
        raise ValueError(f"invalid inertia: {values}")
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, axes.flatten())
    return float(total), center, values, quat, extras


def main() -> None:
    spec = mujoco.MjSpec.from_file(str(SOURCE_XML))
    for actuator in list(spec.actuators):
        target = actuator.target
        target_name = target if isinstance(target, str) else target.name
        if target_name in HEAD_JOINTS:
            spec.delete(actuator)
    for exclude in list(spec.excludes):
        if exclude.bodyname1 in ("neck_pitch", "jaw_soft") or exclude.bodyname2 in ("neck_pitch", "jaw_soft"):
            spec.delete(exclude)
    spec.delete(spec.body("neck"))

    mass, center, inertia, quat, extras = _r6_trunk()
    body = spec.body("trunk_base")
    body.mass = mass
    body.ipos = center
    body.fullinertia = np.full(6, np.nan)
    body.inertia = inertia
    body.iquat = quat
    spec.modelname = "microduck_headless_hd1910_r6"

    # Add the real R6 printed rear bracket and battery mesh to the compiled
    # trunk.  Geometry units are mm; MuJoCo mesh scale converts them to metres.
    # Mesh vertices are in cad_geometry frame (trunk origin at CAD z=120 mm),
    # so the geoms are shifted down by 120 mm in the trunk frame.
    R6_MESH_DST.mkdir(parents=True, exist_ok=True)
    for name, src in R6_MESH_SRC.items():
        shutil.copyfile(src, R6_MESH_DST / f"{name}.stl")
    root = ET.fromstring(spec.to_xml())
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    for name in R6_MESH_SRC:
        ET.SubElement(
            asset, "mesh",
            {"name": name, "file": f"r6_meshes/{name}.stl", "scale": "0.001 0.001 0.001"},
        )
    trunk = next(b for b in root.iter("body") if b.get("name") == "trunk_base")
    for name, rgba, rgba_hex_note in (
        ("r6_backplate", "0.02 0.55 0.58 1", "R6 teal rear bracket"),
        ("r6_battery", "1.0 0.48 0.04 1", "R6 orange 3S battery"),
    ):
        ET.SubElement(
            trunk, "geom",
            {
                "name": name, "type": "mesh", "mesh": name, "pos": "0 0 -0.120",
                "rgba": rgba, "density": "0", "contype": "1", "conaffinity": "1",
                "group": "1", "condim": "3",
            },
        )
    TARGET_XML.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(TARGET_XML))
    checks = {
        "nu": model.nu,
        "njnt": model.njnt,
        "nbody": model.nbody,
        "ngeom": model.ngeom,
        "nmesh": model.nmesh,
        "ncam": model.ncam,
        "total_mass_g": float(np.sum(model.body_mass) * 1000),
        "trunk_mass_g": float(np.asarray(model.body("trunk_base").mass).ravel()[0] * 1000),
        "trunk_com_m": np.asarray(model.body("trunk_base").ipos).ravel().tolist(),
        "trunk_inertia": np.asarray(model.body("trunk_base").inertia).ravel().tolist(),
        "joint_order": [model.joint(i).name for i in range(model.njnt)],
        "actuator_joint_order": [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]],
        "r6_geoms": [model.geom(i).name for i in range(model.ngeom) if model.geom(i).name.startswith("r6_")],
    }
    assert checks["nu"] == 10 and checks["njnt"] == 11
    assert checks["actuator_joint_order"] == LEG_JOINTS
    assert not any(model.joint(i).name in HEAD_JOINTS for i in range(model.njnt))
    assert all(name not in [model.body(i).name for i in range(model.nbody)] for name in ("neck", "jaw_soft"))
    assert checks["r6_geoms"] == ["r6_backplate", "r6_battery"], checks["r6_geoms"]
    # Old 552.3 g estimate (battery already lumped in) + 20.47 g solid-PLA
    # bracket + 12.96 g M3 post/screw/nut/washer sets.
    assert abs(checks["total_mass_g"] - 585.75) < 0.15, checks["total_mass_g"]

    r6_summary = [
        {
            "name": p["name"], "source": p["source"],
            "volume_cm3": round(p["volume_cm3"], 4),
            "mass_g": round(p["mass"] * 1000.0, 4),
            "density_kg_m3": round(p["density"], 2),
            "com_trunk_m": [round(float(v), 6) for v in p["com"]],
            "note": p["note"],
        }
        for p in extras
    ]
    REPORT.write_text(
        json.dumps({
            "source": str(SOURCE_XML),
            "geometry": "headless full-collision core + R6 Flat rear plate and Pack battery meshes",
            "home10": HOME10, "r6_layout": R6_LAYOUT, "checks": checks,
            "r6_components": r6_summary,
            "r6_mass_warning": "Battery is the 147 g nominal datasheet mass, not weighed. "
                               "Backplate is CAD volume at solid PLA 1.24 g/cm3 (upper bound), "
                               "not a print-setting or weighed mass. Replace with measured values "
                               "before treating the model as the actual R6 machine.",
        }, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(checks, indent=2))
    print("R6 components:")
    for row in r6_summary:
        print(row["name"], row["mass_g"], "g", row["note"])


if __name__ == "__main__":
    main()
