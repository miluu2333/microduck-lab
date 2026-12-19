"""Render a 4-panel comparison from saved MuJoCo states, at their recorded 25 Hz."""
import argparse
from pathlib import Path

import imageio.v2 as iio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from assembly_model import build_robot_spec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('states', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    qpos = np.load(args.states)
    spec = build_robot_spec()
    spec.worldbody.add_geom(name='preview_ground', type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[1.3, 1.3, 0.02], rgba=[0.23, 0.28, 0.33, 1])
    model = spec.compile()
    data = mujoco.MjData(model)
    assert qpos.shape[2] == model.nq
    width, height = 300, 260
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 0.48, 130, -14
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    labels = ['Stand', 'Turn left', 'Turn right', 'Squat and rise']
    font = ImageFont.load_default(size=17)
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        frames = []
        for frame_index, states in enumerate(qpos):
            canvas = Image.new('RGB', (width*2, (height+30)*2), (20, 27, 34))
            draw = ImageDraw.Draw(canvas)
            for index, state in enumerate(states):
                data.qpos[:] = state
                # mjlab environments occupy separate origins. Translation of
                # each render camera follows the simulated torso on its tile.
                data.qpos[:2] = state[:2] - qpos[0, index, :2]
                camera.lookat[:] = [data.qpos[0], data.qpos[1], 0.108]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera, scene_option=option)
                x, y = index % 2 * width, index // 2 * (height+30)
                canvas.paste(Image.fromarray(renderer.render()), (x, y+30))
                draw.text((x+10, y+6), labels[index], font=font, fill=(235,241,242))
                draw.text((x+238, y+6), f'{frame_index/25:.2f} s', font=font, fill=(172,193,197))
            frames.append(np.asarray(canvas))
    with iio.get_writer(str(args.out), fps=25, codec='libx264', macro_block_size=2) as writer:
        for frame in frames:
            writer.append_data(frame)
    frames_mid = Image.fromarray(frames[len(frames)//2])
    frames_mid.save(args.out.with_suffix('.png'))


if __name__ == '__main__':
    main()
