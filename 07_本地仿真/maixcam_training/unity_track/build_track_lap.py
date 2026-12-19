"""Build the ordered lap and a MuJoCo height field from Unity's original collision meshes."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric

ROOT = Path(__file__).parent


def rasterize(v, f, origin, step, shape, *, heights=False):
    if not heights:
        im = Image.new('L', shape[::-1])
        draw = ImageDraw.Draw(im)
        xy = (v[:, :2] - origin) / step
        for tri in xy[f]:
            draw.polygon([tuple(p) for p in tri], fill=255)
        return np.asarray(im) > 0
    grid = np.full(shape, 0.001, dtype=float)
    for tri in v[f]:
        xy = (tri[:, :2] - origin) / step
        pos = xy.min(axis=0).astype(int).clip(0)
        end = np.ceil(xy.max(axis=0)).astype(int) + 1
        x, y = np.meshgrid(np.arange(pos[0], min(end[0], shape[1])), np.arange(pos[1], min(end[1], shape[0])))
        mat = (xy[1:] - xy[0]).T
        if abs(np.linalg.det(mat)) < 1e-7:
            continue
        uv = (np.stack((x, y), -1) - xy[0]) @ np.linalg.inv(mat).T
        inside = (uv >= -1e-7).all(axis=-1) & (uv.sum(axis=-1) <= 1.0000001)
        z = tri[0, 2] + uv @ (tri[1:, 2] - tri[0, 2])
        grid[y[inside], x[inside]] = np.maximum(grid[y[inside], x[inside]], z[inside])
    return grid


def main():
    source = np.load(ROOT / 'unity_track0_geometry.npz')
    road, ramp, checkpoints = (source[k] for k in ('road_v', 'ramp_v', 'checkpoints'))
    origin, step = np.array([-6.6, -2.75]), 0.01
    shape = (871, 681)
    lane = rasterize(road, source['road_f'], origin, step, shape)
    grade = rasterize(ramp, source['ramp_f'], origin, step, shape, heights=True)
    dist = distance_transform_edt(lane) * step
    safe = dist >= 0.08
    points = np.argwhere(safe)
    raw = (checkpoints[:, :2] - origin)[:, ::-1] / step
    nearest = points[cKDTree(points).query(raw)[1]]
    assert np.linalg.norm(nearest - raw, axis=1).max() * step < 0.13
    costs = np.where(safe, 1 + (0.12 / np.maximum(dist, 0.01))**3, np.inf)
    finder = MCP_Geometric(costs)
    route, cp = [], []
    for idx, start in enumerate(nearest):
        end = nearest[(idx + 1) % len(nearest)]
        # A centre-line shortcut at the throat can hit the next gate without
        # circling the island. Force the original road around the first island.
        required = {3: [(-5.42, 3.94), (-6.08, 4.60), (-5.43, 5.22)]}
        via_xy = np.asarray(required.get(idx, ()), dtype=float).reshape(-1, 2)
        via_cells = ((via_xy - origin) / step)[:, ::-1]
        via = points[cKDTree(points).query(via_cells)[1]] if len(via_cells) else []
        anchors = [start, *via, end]
        cp.append(len(route))
        for a, b in zip(anchors, anchors[1:]):
            finder.find_costs([tuple(a)], [tuple(b)], find_all_ends=True)
            route.extend(finder.traceback(tuple(b))[:-1])
    route = np.asarray(route)
    # Smooth over 12 cm before extracting tangent and speed limits.
    xy = gaussian_filter1d(route[:, ::-1].astype(float) * step + origin, 12, axis=0, mode='wrap')
    cells = np.rint((xy - origin) / step).astype(int)
    margin = dist[cells[:, 1], cells[:, 0]]
    assert margin.min() > 0.075, margin.min()
    z = grade[cells[:, 1], cells[:, 0]]
    perimeter = float(np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1).sum())
    np.savez_compressed(ROOT / 'unity_track0_lap.npz', road=lane, height=grade.astype(np.float32),
                        origin=origin, step=step, route=np.column_stack((xy, z)), checkpoint_indices=cp)
    image = Image.open(ROOT / 'unity_track0.png').convert('RGB')
    lo = road[:, :2].min(axis=0)
    coords = (xy - lo) * 150 + 10
    coords[:, 1] = image.height - coords[:, 1]
    ImageDraw.Draw(image).line([tuple(p) for p in np.r_[coords, coords[:1]]], fill='#18a178', width=3)
    image.save(ROOT / 'unity_track0_lap.png')
    ramp_line = grade[:, np.argmin(abs(origin[0] + np.arange(shape[1])*step + 0.27))]
    # Three cells reliably exclude the seam and distinguish uphill/downhill.
    grade_slope = np.rad2deg(np.arctan((ramp_line[3:] - ramp_line[:-3]) / (3*step)))
    report = dict(checkpoints=len(cp), lap_length_m=perimeter, minimum_center_clearance_m=float(margin.min()),
                  ramp_height_m=float(grade.max() - 0.001),
                  ramp_center_max_up_deg=float(grade_slope.max()),
                  ramp_center_max_down_deg=float(-grade_slope.min()),
                  ramp_center_95_percent_slope_deg=float(np.quantile(abs(grade_slope)[abs(grade_slope)>1], .95)))
    (ROOT / 'unity_track0_lap.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
