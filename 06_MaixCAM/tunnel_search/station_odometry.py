"""Stationary-foot odometry for live scans and independent trajectory replay."""
import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from mount_bench import Bench


def rotation(q):
    a=np.empty(9);mj.mju_quat2Mat(a,q);return a.reshape(3,3)


def level(yaw):
    c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[c,-s],[s,c]])


def foot_vectors(model,d,joints,attitude):
    d.qpos[:7]=[0,0,0,1,0,0,0];d.qpos[7:]=joints;mj.mj_forward(model,d)
    foot=np.array([d.site(k+'_foot').xpos for k in ('left','right')])
    return (foot-d.body('trunk_base').xpos)@rotation(attitude).T


class SupportTracker:
    """Track a decoded marker from its image until the floor scan finishes."""
    def __init__(self,model):
        self.model=model
        self.fk=mj.MjData(model)
        self.target=None
        self.ticks=0

    def read(self,body):
        q=body.d.qpos
        R=rotation(q[3:7])
        yaw=math.atan2(R[1,0],R[0,0])
        return level(yaw),foot_vectors(self.model,self.fk,q[7:],q[3:7])[:,:2]

    def anchor(self,body,est):
        self.target=None
        self.ticks=0
        if all(body.sample()['feet']):
            self.axes,self.feet=self.read(body)
            self.target=self.axes@np.array([est['forward'],est['left']])

    def update(self,body,s):
        if self.target is None:return
        if not all(s['feet']):
            self.target=None
            return
        self.axes,feet=self.read(body)
        delta=self.feet-feet
        if np.linalg.norm(delta[0]-delta[1])>.001:
            self.target=None
            return
        self.target-=delta.mean(axis=0)
        self.feet=feet
        self.ticks+=1

    def estimate(self):
        return None if self.target is None else self.axes.T@self.target


def replay(folder):
    logs=json.loads((folder/'branch/B/adjust.json').read_text())
    with np.load(folder/'trajectory.npz') as tr:q=tr['qpos']
    b=Bench(None);fk=mj.MjData(b.m);rows=[]
    try:
        floor=b.m.geom('floor').id;feet=[b.m.geom(k+'_foot_collision').id for k in ('left','right')]
        for e in logs:
            if e['event']!='decision':continue
            k=round(e['t']/.02)-1
            o=next(v for v in reversed(logs[:logs.index(e)]) if v['event']=='view_sample' and v['estimate'])
            i=o['tick']-1;est=o['estimate'];vec=np.array([est['forward'],est['left']])
            angle=lambda j:math.atan2(rotation(q[j,3:7])[1,0],rotation(q[j,3:7])[0,0])
            travel=np.zeros(2);prev=None;both=0;slips=[]
            for j in range(i,k+1):
                b.d.qpos[:]=q[j];mj.mj_forward(b.m,b.d)
                pairs=[set(v.geom) for v in b.d.contact];contact=all({floor,f} in pairs for f in feet)
                local=foot_vectors(b.m,fk,q[j,7:],q[j,3:7])
                if prev is not None and prev[1] and contact:
                    ds=(prev[0]-local)[:,:2];travel+=ds.mean(axis=0);both+=1
                    slips.append(float(np.linalg.norm(ds[0]-ds[1])))
                prev=local,contact
            ref=level(angle(k)).T@(np.array([1.2,-1.1])-q[k,:2])
            corrected=level(angle(k)).T@(level(angle(i))@vec-travel)
            rows.append(dict(start=i+1,end=k+1,ticks=k-i,supported_ticks=both,
                             full_support=both==k-i,stale_error_cm=100*np.linalg.norm(vec-ref),
                             corrected_error_cm=100*np.linalg.norm(corrected-ref),
                             predicted_cm=(100*corrected).tolist(),truth_cm=(100*ref).tolist(),
                             max_foot_disagreement_cm=100*max(slips,default=0)))
    finally:b.close()
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=replay(a.folder);text=json.dumps(rows,indent=2);a.out.write_text(text);print(text)
