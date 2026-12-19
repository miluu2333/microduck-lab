"""Dynamic mounted-camera scan. ONNX controls legs, rate-limited position references
control four head joints. Only initial placement uses the test-point pose.
"""
import argparse,json,math
from pathlib import Path
import cv2,numpy as np,mujoco as mj
from physical_body import Body
from mount_bench import Bench

def trial(out,station,target='B',dark=False,sequence=None,inform=False):
    bench=Bench(target,True,dark);body=Body(bench.m);bench.d=body.d
    x,y,a=(0,0,0) if station=='S' else (1.2,-1.1,-math.pi/2)
    body.d.qpos[:2]=[x,y];body.d.qpos[3:7]=[math.cos(a/2),0,0,math.sin(a/2)];mj.mj_forward(body.m,body.d)
    ref=body.d.qpos[bench.addr].copy();rows=[];trim=np.zeros(4);drive=ref.copy()
    try:
        for view,joints in sequence or [('ahead',[20,20,0,0]),('up',[50,-55,0,0]),('down',[-20,25,0,0]),('left',[20,20,90,0]),('center',[20,20,0,0]),('right',[20,20,-90,0]),('return',[20,20,0,0])]:
            goal=np.deg2rad(joints);stable=0;reason='timeout';start=body.d.time;min_up=1;peak=0
            for t in range(360):
                ref+=np.clip(goal-ref,-math.radians(.8),math.radians(.8));residual=ref-body.d.qpos[bench.addr];trim=np.clip(trim+.02*1.6*residual,-.32,.32);want=np.clip(ref+trim,bench.limits[:,0],bench.limits[:,1]);drive+=np.clip(want-drive,-math.radians(.8),math.radians(.8));s=body.tick('pose',head_targets=drive,head_command=ref-body.zero[5:9] if inform else None);err=max(abs(goal-body.d.qpos[bench.addr]));min_up=min(min_up,s['up']);peak=max(peak,math.hypot(s['x']-x,s['y']-y))
                if min_up<.90 or not .07<s['z']<.18 or peak>.08:reason='unstable';break
                good=err<math.radians(5) and all(s['feet']) and max(abs(body.d.qvel[[body.m.joint(n).dofadr[0] for n in ('neck_pitch','head_pitch','head_yaw','head_roll')]]))<.35
                stable=stable+1 if good else 0
                if stable>=5:reason='ready';break
            im,r=bench.capture();fn=f'{station}-{view}.png';cv2.imencode('.png',cv2.cvtColor(im,cv2.COLOR_RGB2BGR))[1].tofile(str(out/fn));rows.append(dict(station=station,view=view,file=fn,reason=reason,elapsed_s=round(body.d.time-start,3),t=round(body.d.time,3),max_error_deg=round(math.degrees(err),2),min_up=round(min_up,4),max_xy_drift_m=round(peak,4),**r))
            if reason!='ready':break
        return rows
    finally:bench.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);d=p.parse_args().out;d.mkdir(parents=True,exist_ok=False);rows=[]
    for key in ('S','B'):rows+=trial(d,key)
    (d/'dynamic.json').write_text(json.dumps(rows,indent=2));print([(r['station'],r['view'],r['reason'],r['max_error_deg'],r['near_sign'],r['red'],r['clearance']) for r in rows])
