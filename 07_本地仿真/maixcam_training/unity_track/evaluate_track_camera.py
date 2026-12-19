"""Compare the board's white-road detector on the actual Unity lane raster.

This geometry-only projection uses an ideal pinhole, the Unity lane footprint,
and samples the heightfield along each camera ray. The report is a visual
input check and is independent of the locomotion policy.
"""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.parents[2] / '06_MaixCAM/device/microduck_app'))
from track_vision import detect_track
from wide_track_vision import detect_wide_road

WIDTH, HEIGHT = 160, 120


def project(data, origin, yaw, pitch=14., hfov=68.):
    theta = np.deg2rad(pitch)
    forward = np.array([np.cos(yaw), np.sin(yaw), 0.])
    side = np.array([np.sin(yaw), -np.cos(yaw), 0.])
    vertical = np.array([0., 0., 1.])
    optical = forward * np.cos(theta) - vertical * np.sin(theta)
    up = forward * np.sin(theta) + vertical * np.cos(theta)
    x, y = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    focal = WIDTH / (2 * np.tan(np.deg2rad(hfov / 2)))
    ray = optical + (x[..., None] - (WIDTH - 1)/2) / focal * side - (y[..., None] - (HEIGHT - 1)/2) / focal * up
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    pending = np.ones_like(mask)
    raster = data['height']
    for distance in np.arange(.09, 1.62, .02):
        pos = origin + ray * distance
        i, j = np.rint((pos[..., :2] - data['origin']) / data['step']).astype(int).transpose(2, 0, 1)
        valid = (i >= 0) & (j >= 0) & (i < raster.shape[1]) & (j < raster.shape[0])
        i = i.clip(0, raster.shape[1]-1)
        j = j.clip(0, raster.shape[0]-1)
        hit = pending & (pos[..., 2] <= raster[j, i])
        mask |= hit & valid & data['road'][j, i]
        pending &= ~hit
        if not pending.any():
            break
    return np.where(mask, 235, 25).astype(np.uint8)


def main():
    with np.load(ROOT / 'unity_track0_lap.npz') as src:
        data = dict(src)
    route = data['route']
    checkpoints = data['checkpoint_indices']
    examples = Image.new('RGB', (WIDTH*4, (HEIGHT+18)*2), '#101826')
    report = {}
    compare = detect_wide_road if "--wide" in sys.argv else detect_track
    tag = "_wide" if compare is detect_wide_road else ""
    for n, (label, sections) in enumerate({'straight': (27,), 'ring_a': (3,),
                                           'ring_b': (9,), 'ramp': (26,)}.items()):
        all_errors = []
        valid_offsets = 0
        offset_trials = 0
        for k in sections:
            indices = np.linspace(checkpoints[k], checkpoints[k+1] if k < len(checkpoints)-1 else len(route), 13, endpoint=False).astype(int)
            for ordinal, index in enumerate(indices):
                x, y, z = route[index]
                before = route[(index - 6) % len(route)]
                after = route[(index + 6) % len(route)]
                yaw = np.arctan2(*(after - before)[[1, 0]])
                loc = np.array([x, y, z + .18])
                img = project(data, loc, yaw)
                found = compare(img.tobytes(), WIDTH, HEIGHT)
                all_errors.append(None if found is None else found.error_px)
                if ordinal in (3, 9) and k == sections[0]:
                    tile = Image.fromarray(img).convert('RGB')
                    if found:
                        draw = ImageDraw.Draw(tile)
                        draw.line((found.left, found.row, found.right, found.row), fill='#31a8ff', width=2)
                        mid = (found.left+found.right)//2
                        draw.ellipse((mid-3, found.row-3, mid+3, found.row+3), fill='#ff7c45')
                    row = int(ordinal == 9)
                    examples.paste(tile, (n*WIDTH, row*(HEIGHT+18)))
                    ImageDraw.Draw(examples).text((n*WIDTH+4, HEIGHT+row*(HEIGHT+18)+2), f'{label} - {"OK" if found else "LOST"}', fill='white')
                if ordinal % 3 == 0:
                    delta = np.array([-np.sin(yaw), np.cos(yaw), 0]) * 0.045
                    left = compare(project(data, loc + delta, yaw).tobytes(), WIDTH, HEIGHT)
                    right = compare(project(data, loc - delta, yaw).tobytes(), WIDTH, HEIGHT)
                    valid_offsets += int(bool(left and right and left.error_px > right.error_px))
                    offset_trials += 1
        errors = [e for e in all_errors if e is not None]
        report[label] = dict(frames=len(all_errors), detections=len(errors),
                             valid_offset_pairs=valid_offsets, offset_pair_tests=offset_trials,
                             median_abs_px=float(np.median(np.abs(errors))) if errors else None)
    examples.save(ROOT / f"unity_track0_vision{tag}.png")
    (ROOT / f"unity_track0_vision{tag}.json").write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
