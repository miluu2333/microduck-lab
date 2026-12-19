"""Map native FreeCAD envelopes into the original articulated MicroDuck."""
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
MICRODUCK_WALK_XML = (ROOT.parent.parent / '12_复刻参考/microduck-replica/software/training'
                      / 'src/mjlab_microduck/robot/microduck/robot_walk.xml')
GEOMETRY = ROOT / 'cad_geometry.json'
# Nominal values in grams, adjustable after weighing the assembled parts.
REAR_MASS_G = {'MainPCB': 15, 'DisplayBezel': 14, 'ExtensionPCB': 17,
               'FanEnvelope': 5, 'FanBar1': 0.5, 'FanBar2': 0.5,
               'Spacer1': 1.25, 'Spacer2': 1.25, 'Spacer3': 1.25, 'Spacer4': 1.25,
               'ConnectorEnvelopes': 5}
# Estimated masses included in jaw_soft's composite inertia in the stock model.
REMOVE_MASS_G = {'pcb__raspberry_pi_zero_2_w': 10, 'elec_rpi_robot_hat_pcb': 10}
REAR_COLLISION = {'MainPCB', 'ExtensionPCB', 'DisplayBezel', 'FanEnvelope'}


def shift(mass, displacement):
    return mass * (np.dot(displacement, displacement) * np.eye(3)
                   - np.outer(displacement, displacement))


def part_tensor(mass, dimensions):
    x, y, z = dimensions ** 2
    return np.diag([y + z, x + z, x + y]) * mass / 12


def update_inertia(spec, model, body_id, deltas):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
    body = spec.body(name)
    old_mass = model.body_mass[body_id]
    old_com = model.body_ipos[body_id]
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.body_iquat[body_id])
    rotation = rotation.reshape(3, 3)
    old_tensor = rotation @ np.diag(model.body_inertia[body_id]) @ rotation.T
    mass = old_mass + sum(p[0] for p in deltas)
    center = (old_mass * old_com + sum(p[0] * p[1] for p in deltas)) / mass
    tensor = old_tensor + shift(old_mass, old_com - center)
    for weight, position, own_tensor in deltas:
        tensor += own_tensor + shift(weight, position - center)
    principal = np.linalg.eigvalsh(tensor)
    if mass <= 0 or principal[0] <= 0 or principal[2] > principal[0] + principal[1]:
        raise ValueError(f'Invalid fitted inertia for {name}: {principal}')
    body.mass = mass
    body.ipos = center
    body.fullinertia = [tensor[0, 0], tensor[1, 1], tensor[2, 2],
                        tensor[0, 1], tensor[0, 2], tensor[1, 2]]
    return {'old_kg': old_mass, 'new_kg': mass, 'new_com_local_m': center.tolist()}


def build_robot_spec(audit=None):
    shapes = json.loads(GEOMETRY.read_text(encoding='utf-8'))['shapes']
    spec = mujoco.MjSpec.from_file(str(MICRODUCK_WALK_XML))
    spec.memory = 16 * 1024 * 1024
    stock = spec.compile()
    data = mujoco.MjData(stock)
    mujoco.mj_forward(stock, data)
    trunk = stock.body('trunk_base').id
    jaw = stock.body('jaw_soft').id
    root_pos = data.xpos[trunk]
    root_rotation = data.xmat[trunk].reshape(3, 3)
    body = spec.body('trunk_base')
    additions = []
    for key, grams in REAR_MASS_G.items():
        shape = shapes[key]
        center = np.array(shape['center_mm']) / 1000
        dimensions = np.array(shape['size_mm']) / 1000
        mass = grams / 1000
        position = root_rotation.T @ (center - root_pos)
        additions.append((mass, position, root_rotation.T @ part_tensor(mass, dimensions) @ root_rotation))
        if key in REAR_COLLISION:
            body.add_geom(name=f'maix_{key}', type=mujoco.mjtGeom.mjGEOM_BOX,
                          pos=position, size=dimensions / 2, mass=0,
                          group=2, contype=0, conaffinity=0,
                          rgba=[0.12, 0.33, 0.28, 1.0])
            # Match the native scene's collision group. No hidden physical mass.
            body.add_geom(name=f'maix_{key}_collision', type=mujoco.mjtGeom.mjGEOM_BOX,
                          pos=position, size=dimensions / 2, mass=0,
                          group=3, contype=1, conaffinity=1, rgba=[0.2, 0.5, 0.3, 0.2])
    removals = []
    jaw_rotation = data.xmat[jaw].reshape(3, 3)
    for geom in list(spec.body('jaw_soft').geoms):
        if geom.meshname not in REMOVE_MASS_G:
            continue
        mesh = stock.mesh(geom.meshname)
        indices = slice(mesh.vertadr[0], mesh.vertadr[0] + mesh.vertnum[0])
        vertices = stock.mesh_vert[indices]
        dimensions = np.ptp(vertices, axis=0)
        geom_id = next(i for i in range(stock.ngeom)
                       if stock.geom_bodyid[i] == jaw and stock.geom_dataid[i] == mesh.id
                       and stock.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH)
        world_rotation = data.geom_xmat[geom_id].reshape(3, 3)
        local_rotation = jaw_rotation.T @ world_rotation
        vertex_center = (vertices.max(axis=0) + vertices.min(axis=0)) / 2
        center = jaw_rotation.T @ (data.geom_xpos[geom_id] - data.xpos[jaw])
        center += local_rotation @ vertex_center
        mass = -REMOVE_MASS_G[geom.meshname] / 1000
        removals.append((mass, center, local_rotation @ part_tensor(mass, dimensions) @ local_rotation.T))
        spec.delete(geom)
    assert len(removals) == len(REMOVE_MASS_G)
    trunk_audit = update_inertia(spec, stock, trunk, additions)
    jaw_audit = update_inertia(spec, stock, jaw, removals)
    spec.modelname = 'microduck_maixcam_rear'
    if audit is not None:
        fitted = spec.compile()
        audit.update(stock_total_kg=float(stock.body_mass.sum()), fitted_total_kg=float(fitted.body_mass.sum()),
                     original_motors=int(stock.nu), fitted_motors=int(fitted.nu),
                     trunk=trunk_audit, jaw=jaw_audit, rear_assumed_g=REAR_MASS_G,
                     removed_head_boards_assumed_g=REMOVE_MASS_G,
                     frame_origin_cad_mm=(root_pos * 1000).tolist())
    return spec


if __name__ == '__main__':
    result = {}
    spec = build_robot_spec(result)
    target_assets = ROOT / 'assets'
    target_assets.mkdir(exist_ok=True)
    for mesh in spec.meshes:
        if mesh.file:
            source = MICRODUCK_WALK_XML.parent / spec.meshdir / mesh.file
            target = target_assets / Path(mesh.file).name
            if not target.exists():
                shutil.copy2(source, target)
    spec.meshdir = 'assets'
    spec.to_file(str(ROOT / 'microduck_maixcam.xml'))
    verified = mujoco.MjModel.from_xml_path(str(ROOT / 'microduck_maixcam.xml'))
    assert verified.nu == 14 and abs(verified.body_mass.sum() - result['fitted_total_kg']) < 1e-7
    (ROOT / 'mass_audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
