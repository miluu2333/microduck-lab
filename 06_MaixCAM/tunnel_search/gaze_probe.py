"""Mounted camera only: probe visibility during short approaches (simulation)."""
from pathlib import Path
import math,json,argparse
import cv2,numpy as np,mujoco as mj
from physical_body import Body
from mount_bench import Bench,mounted_tag

def probe(out,start=-.23,y=0,neck=35,pitch=-25):
    out.mkdir(parents=True,exist_ok=False);cam=Bench(None);b=Body(cam.m);cam.d=b.d;b.d.qpos[:2]=[start,y];mj.mj_forward(b.m,b.d)
    goal=np.deg2rad([neck,pitch,0,0]);ref=b.d.qpos[cam.addr].copy();trim=np.zeros(4);rows=[]
    try:
        for i in range(220):
            ref+=np.clip(goal-ref,-.014,.014);trim=np.clip(trim+.032*(ref-b.d.qpos[cam.addr]),-.32,.32);walk=i>=120
            s=b.tick('walk' if walk else 'pose',vx=.15 if walk else 0.,head_command=ref-b.zero[5:9],head_targets=np.clip(ref+trim,*cam.limits.T),walking_gaze=walk)
            if s['up']<.90 or not .07<s['z']<.18: print('unstable',i);break
            if i%4:continue
            img,r=cam.capture();code,pts=mounted_tag(img,close_view=True);uv=None if code is None else pts.mean(axis=0).round(1).tolist();row=dict(i=i,x=round(s['x'],3),y=round(s['y'],3),code=code,uv=uv,tilt=r['pitch_up']);rows.append(row)
            if i>=112:print(row)
        (out/'probe.json').write_text(json.dumps(rows,indent=2))
    finally:cam.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--neck',type=float,default=35);p.add_argument('--pitch',type=float,default=-25);a=p.parse_args();probe(a.out,neck=a.neck,pitch=a.pitch)
