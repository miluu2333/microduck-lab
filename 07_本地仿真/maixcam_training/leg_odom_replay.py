"""Offline fixed-sole odometry. JSONL input: t (seconds), support (left/right/none), q (named measured model radians)."""
import argparse, json, math
from pathlib import Path
import mujoco as mj
import numpy as np

class LegOdom:
    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(Path(__file__).with_name('microduck_maixcam.xml')))
        self.d = mj.MjData(self.m)
        self.names = [s+'_'+j for s in ('left','right') for j in ('hip_yaw','hip_roll','hip_pitch','knee','ankle')]
        self.pose = np.eye(4); self.side = self.t = None; self.distance = 0.

    def update(self,t,support,q):
        if not math.isfinite(t) or (self.t is not None and t<=self.t):
            self.side=None
            raise ValueError('timestamps must increase')
        gap = self.t is None or t-self.t>0.1
        self.t=t
        status='hold'
        if support not in ('left','right') or not all(isinstance(q.get(n),(int,float)) and math.isfinite(q[n]) for n in self.names):
            self.side=None
        else:
            for n in self.names: self.d.qpos[self.m.joint(n).qposadr[0]]=q[n]
            mj.mj_kinematics(self.m,self.d)
            # FK is evaluated at the neutral free-base pose; remove its nonzero height.
            trunk=self.d.body('trunk_base'); foot=self.d.site(support+'_foot'); T=np.eye(4)
            R=trunk.xmat.reshape(3,3).T
            T[:3,:3]=R@foot.xmat.reshape(3,3); T[:3,3]=R@(foot.xpos-trunk.xpos)
            if gap or self.side!=support:
                self.anchor=self.pose@T; status='anchor'
            else:
                pose=self.anchor@np.linalg.inv(T)
                self.distance+=float(np.linalg.norm(pose[:2,3]-self.pose[:2,3])); self.pose=pose; status='estimate'
            self.side=support
        x,y,z=self.pose[:3,3];return dict(t=t,status=status,x_m=x,y_m=y,z_m=z,yaw_rad=math.atan2(self.pose[1,0],self.pose[0,0]),path_xy_m=self.distance)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('jsonl',type=Path);args=p.parse_args();o=LegOdom()
    for line in args.jsonl.read_text(encoding='utf8').splitlines():
        if line.strip(): print(json.dumps(o.update(**json.loads(line))))
