"""Extract original Unity track meshes and checkpoints in metres, using the packaged scene."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
import UnityPy
from UnityPy.helpers.MeshHelper import MeshHandler


def vector(value):
    return np.array([value.x, value.y, value.z])


def matrix(t):
    q = t.m_LocalRotation
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix() * vector(t.m_LocalScale)
    out[:3, 3] = vector(t.m_LocalPosition)
    return matrix(t.m_Father.read()) @ out if t.m_Father else out


def extract(data, out):
    files = ['level0', 'sharedassets0.assets', 'resources.assets']
    env = UnityPy.load(*(str(data / name) for name in files))
    objects = [o.read() for o in env.objects if o.assets_file.name == 'level0' and o.type.name == 'Transform']
    root = next(t for t in objects if not t.m_Father and t.m_GameObject.read().m_Name == 'track')
    track = next(c.read() for c in root.m_Children if c.read().m_GameObject.read().m_Name == '赛道0')
    children = {c.read().m_GameObject.read().m_Name: c.read() for c in track.m_Children}
    # Unity (right, up, forward) maps to MuJoCo (right, forward, up).
    swap = [0, 2, 1]
    mesh_stats = {}
    npz = {}
    data_matrices = {}
    for key, node in [('road', track), ('ramp', children['坡道2'])]:
        go = node.m_GameObject.read()
        collider = next(p.component.read() for p in go.m_Component if p.component.deref().type.name == 'MeshCollider')
        mesh_ptr = collider.m_Mesh
        handler = MeshHandler(mesh_ptr.read())
        handler.process()
        tf = matrix(node)
        vertices = (np.asarray(handler.m_Vertices) @ tf[:3, :3].T + tf[:3, 3])[:, swap]
        faces = np.concatenate(handler.get_triangles()).astype(np.int32)
        if np.linalg.det(tf[:3, :3]) > 0:
            faces = faces[:, ::-1]
        npz[f'{key}_v'] = vertices
        npz[f'{key}_f'] = faces
        mesh_stats[key] = dict(name=go.m_Name, asset_id=mesh_ptr.path_id, vertices=len(vertices),
                               triangles=len(faces), minimum_m=vertices.min(axis=0).tolist(),
                               maximum_m=vertices.max(axis=0).tolist())
        data_matrices[key] = tf.tolist()
    checkpoints = []
    for p in children['检查点'].m_Children:
        t = p.read()
        center = matrix(t)[:3, 3][swap].tolist()
        checkpoints.append(dict(name=t.m_GameObject.read().m_Name, position_m=center))
    npz['checkpoints'] = np.array([p['position_m'] for p in checkpoints])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'unity_track0_geometry.npz', **npz)
    report = dict(files={name: hashlib.sha256((data / name).read_bytes()).hexdigest() for name in files},
                  unity_layout_count=len(root.m_Children), meshes=mesh_stats, checkpoints=checkpoints,
                  axis_order={'mujoco': 'x/y/z', 'unity': 'x/z/y'}, unity_world_transforms=data_matrices)
    (out / 'unity_track0_source.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    vertices = npz['road_v']
    low, high = vertices[:, :2].min(axis=0), vertices[:, :2].max(axis=0)
    px_per_m = 150
    size = np.ceil((high - low) * px_per_m).astype(int) + 20
    def project(xy):
        px = (xy[..., :2] - low) * px_per_m + 10
        px[..., 1] = size[1] - px[..., 1]
        return px
    canvas = Image.new('RGB', tuple(size), (27, 31, 38))
    draw = ImageDraw.Draw(canvas)
    for key, color in (('road', (230, 232, 234)), ('ramp', (240, 126, 57))):
        v, faces = npz[f'{key}_v'], npz[f'{key}_f']
        points = project(v)
        for tri in points[faces]:
            draw.polygon([tuple(point) for point in tri], fill=color)
    font = ImageFont.truetype('arial.ttf', 18)
    for k, point in enumerate(project(npz['checkpoints'])):
        x, y = point.tolist()
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill='#2297ed')
        draw.text((x + 8, y - 9), str(k), fill='#2297ed', font=font)
    canvas.save(out / 'unity_track0.png')
    print(json.dumps(report['meshes'], ensure_ascii=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('unity_data', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    extract(args.unity_data, args.out)
