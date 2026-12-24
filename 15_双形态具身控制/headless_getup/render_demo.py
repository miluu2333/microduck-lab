"""Render a labelled native MuJoCo demo of a five-second-class get-up policy.

Uses the same independent native 4.0.1 + BAM-HD1910 simulator as
``verify_native.py``.  No GPU training config, no MuJoCo-Warp: the rendered
frames are the physics that the native verifier checks.  Run with the GPU
environment Python (it has Mujoco 4.0.1, BAM, Pillow and imageio); invoking it
through ``quiet3070.cmd`` keeps rendering low-priority as well.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_native as vn  # noqa: E402

CAPTIONS = {
    "stand_nominal": "站立保持（成功）",
    "crouch": "深蹲 → 站起（成功）",
    "face_down": "俯卧 → 站起（成功）",
    "face_up": "仰躺 → 站起（未成功）",
    "side_left": "左侧躺 → 站起（未成功）",
    "side_right": "右侧躺 → 站起（未成功）",
    "random_06": "前倾 43° → 站起（成功）",
    "random_09": "前倾 35° → 站起（成功）",
    "random_11": "前倾 19° → 站起（成功）",
    "sit": "坐姿 → 站起（未成功）",
}


def font(size: int) -> ImageFont.FreeTypeFont:
    for name in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf"):
        p = Path(r"C:\Windows\Fonts") / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def draw_caption(tile: np.ndarray, text: str, size: int = 19, small: str | None = None) -> np.ndarray:
    img = Image.fromarray(tile).convert("RGB")
    draw = ImageDraw.Draw(img)
    f = font(size)
    box = draw.textbbox((0, 0), text, font=f)
    tw, th = box[2] - box[0], box[3] - box[1]
    draw.rounded_rectangle((8, 8, 8 + tw + 18, 8 + th + 16), radius=7, fill=(8, 10, 14))
    draw.text((16, 12), text, font=f, fill=(250, 250, 250))
    if small:
        sf = font(max(12, size - 6))
        draw.text((10, img.height - 26), small, font=sf, fill=(235, 235, 235))
    return np.asarray(img)


def render_clip(
    policy: vn.Policy,
    sim: vn.Sim,
    renderer: mj.Renderer,
    camera: mj.MjvCamera,
    name: str,
    joints: np.ndarray,
    quat: np.ndarray,
    z: float,
    steps: int,
    every: int,
    width: int,
    height: int,
) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    sim.reset(joints, quat, z)
    prev = np.zeros(10, dtype=np.float32)

    def grab(control_step: int) -> None:
        camera.lookat[:] = [float(sim.d.qpos[0]), float(sim.d.qpos[1]), 0.070]
        renderer.update_scene(sim.d, camera=camera)
        raw = renderer.render()
        # Handedness/size are already correct; only annotate, never alter physics.
        frames.append(draw_caption(raw, CAPTIONS.get(name, name), small=f"{name}   t={control_step / 50:.1f}s"))

    grab(0)
    for i in range(steps):
        aa = policy(sim.obs(prev)).astype(np.float32)
        sim.bam.q_target[:] = np.clip(vn.HOME + aa, sim.lo, sim.hi)
        for _ in range(4):
            sim.bam.update()
            mj.mj_step(sim.m, sim.d)
        prev = aa
        if (i + 1) % every == 0 or i == steps - 1:
            grab(i + 1)
    return frames


def make_grid(frames: list[list[np.ndarray]], cols: int, tile_w: int, tile_h: int) -> np.ndarray:
    rows = (len(frames) + cols - 1) // cols
    grid = Image.new("RGB", (cols * tile_w, rows * tile_h), (15, 17, 21))
    for k, clip in enumerate(frames):
        img = Image.fromarray(clip).convert("RGB")
        if img.size != (tile_w, tile_h):
            img = img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        grid.paste(img, ((k % cols) * tile_w, (k // cols) * tile_h))
    return np.asarray(grid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", type=Path, required=True, help="*.npz actor dump (or use --onnx with a .onnx)")
    ap.add_argument("--onnx", action="store_true")
    ap.add_argument("--cases", default="face_down,crouch,random_06,random_09,side_left,face_up")
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--steps", type=int, default=400, help="control ticks, 50 Hz (400 = 8 s)")
    ap.add_argument("--fps", type=float, default=16.67)
    ap.add_argument("--tile", default="448x336")
    ap.add_argument("--out-mp4", type=Path, required=True)
    ap.add_argument("--out-poster", type=Path, required=True)
    ap.add_argument("--out-gif", type=Path, default=None)
    ap.add_argument("--archive", type=Path, default=None, help="optional .npz frame archive for later re-encoding")
    args = ap.parse_args()

    tile_w, tile_h = (int(x) for x in args.tile.lower().split("x"))
    every = max(1, int(round(50.0 / args.fps)))
    actual_fps = 50.0 / every
    all_cases = vn.cases(12)
    sim = vn.Sim()
    # Match the native test's physics, only add light for the offscreen renderer.
    sim.m.vis.headlight.ambient[:] = [0.45, 0.45, 0.45]
    sim.m.vis.headlight.diffuse[:] = [0.80, 0.80, 0.80]
    sim.m.vis.headlight.specular[:] = [0.20, 0.20, 0.20]
    sim.m.vis.global_.offwidth = max(sim.m.vis.global_.offwidth, 2048)
    sim.m.vis.global_.offheight = max(sim.m.vis.global_.offheight, 1536)
    policy = vn.Policy(args.policy, onnx_model=args.onnx)
    renderer = mj.Renderer(sim.m, height=tile_h, width=tile_w)
    renderer.enable_shadows = True
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.distance = 0.48
    camera.azimuth = 148.0
    camera.elevation = -18.0

    all_frames: list[list[np.ndarray]] = []
    case_dict = {n: (j, q, zz) for n, j, q, zz in all_cases}
    for name in args.cases.split(","):
        if name not in case_dict:
            raise SystemExit(f"unknown case {name!r}; known: {sorted(case_dict)}")
        j, q, zz = case_dict[name]
        print(f"render {name} ...", flush=True)
        all_frames.append(
            render_clip(policy, sim, renderer, camera, name, j, q, zz, args.steps, every, tile_w, tile_h)
        )

    nframes = min(len(c) for c in all_frames)
    args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(args.out_mp4), fps=actual_fps, codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=None,
    )
    for k in range(nframes):
        writer.append_data(make_grid([c[k] for c in all_frames], args.cols, tile_w, tile_h))
    writer.close()
    print(f"wrote {args.out_mp4} frames={nframes} fps={actual_fps:.2f}", flush=True)

    # Poster: first / mid / final state of every case in a compact labelled sheet.
    fracs = (0.0, 0.25, 0.50, 0.75, 1.0)
    sw, sh = 320, 240
    poster = Image.new("RGB", (len(fracs) * sw, len(all_frames) * sh), (15, 17, 21))
    for r, (name, clip) in enumerate(zip(args.cases.split(","), all_frames)):
        for c, frac in enumerate(fracs):
            idx = min(len(clip) - 1, int(round(frac * (len(clip) - 1))))
            im = Image.fromarray(clip[idx]).convert("RGB").resize((sw, sh), Image.Resampling.LANCZOS)
            poster.paste(im, (c * sw, r * sh))
    args.out_poster.parent.mkdir(parents=True, exist_ok=True)
    poster.save(args.out_poster)
    print(f"wrote {args.out_poster}", flush=True)

    if args.out_gif is not None:
        # Half frame rate, smaller tiles: a lightweight inline preview.
        gif_tiles = []
        for clip in all_frames:
            for im in clip[::2]:
                gif_tiles.append(Image.fromarray(im).convert("RGB").resize((320, 240), Image.Resampling.LANCZOS))
        gif_grid = []
        for k in range(0, nframes, 2):
            grid = Image.new("RGB", (args.cols * 320, ((len(all_frames) + args.cols - 1) // args.cols) * 240), (15, 17, 21))
            for i, clip in enumerate(all_frames):
                grid.paste(Image.fromarray(clip[k]).convert("RGB").resize((320, 240), Image.Resampling.LANCZOS), ((i % args.cols) * 320, (i // args.cols) * 240))
            gif_grid.append(grid)
        gif_grid[0].save(args.out_gif, save_all=True, append_images=gif_grid[1:], duration=int(1000 / (actual_fps / 2)), loop=0, optimize=True)
        print(f"wrote {args.out_gif}", flush=True)

    if args.archive is not None:
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.archive, **{f"clip{i}": np.asarray(c) for i, c in enumerate(all_frames)}, names=np.asarray(args.cases.split(",")))


if __name__ == "__main__":
    main()
