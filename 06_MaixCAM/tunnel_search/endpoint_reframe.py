"""Frozen-pose B reacquisition search after a verified physical micro-adjustment."""
import argparse,json,itertools
from pathlib import Path
import mujoco as mj,numpy as np
from mount_bench import Bench,mounted_tag

def run(d,out):
    out.mkdir(parents=True,exist_ok=False)
    log=json.loads((d/'branch/B/adjust.json').read_text());brake=next(v for v in log if v['event']=='stopped');tick=round(brake['t']/.02)
    with np.load(d/'trajectory.npz') as tr:q=tr['qpos'][tick-1]
    b=Bench(None);rows=[]
    try:
        for neck,pitch,yaw in itertools.product((32,38,44),(-36,-44,-51),(-30,-15,0,15,30)):
            b.d.qpos[:]=q;b.d.qpos[b.addr]=np.deg2rad([neck,pitch,yaw,0]);mj.mj_forward(b.m,b.d)
            b.renderer.update_scene(b.d,camera=b.cam,scene_option=b.opt);im=b.renderer.render();code,corners=mounted_tag(im,close_view=True)
            if code=='B':rows.append(dict(joints=[neck,pitch,yaw,0],edge_px=round(float(min(corners[:,0].min(),191-corners[:,0].max(),corners[:,1].min(),143-corners[:,1].max())),2)))
    finally:b.close()
    rows.sort(key=lambda x:-x['edge_px']);result=dict(source_tick=tick,poses_checked=45,positive=len(rows),candidates=rows);(out/'grid.json').write_text(json.dumps(result,indent=2));print(rows[:3],len(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.input,a.out)
