"""Simulation-only stopping and one-second hold verification."""
import numpy as np

def stop(b,mode):
    start=b.d.qpos[:2].copy();feet=b.sample()['feet'];target=b.zero[5:9];ref=b.d.ctrl[5:9].copy();stable=0;settled=None;peak=0.;slip=0.;up=1.;out='timeout'
    for i in range(160):
        kind='pose';vx=0.;args={}
        if mode.startswith('ramp'):
            dur=int(mode[4:]);kind='walk' if i<dur else 'pose';vx=.15*max(0.,1-(i+1)/dur)
        elif mode.startswith('zero'):
            dur=int(mode[4:]);kind='walk' if i<dur else 'pose'
        elif mode.startswith('head'):
            rate=float(mode[4:]);ref+=np.clip(target-ref,-rate,rate);args=dict(head_command=ref-target,head_targets=ref)
        elif mode!='baseline':raise ValueError(mode)
        s=b.tick(kind,vx,**args);xy=b.d.qpos[:2];peak=max(peak,float(np.linalg.norm(xy-start)));up=min(up,s['up']);quiet=all(s['feet']) and np.linalg.norm(b.d.qvel[:2])<.06 and abs(b.d.qvel[5])<.3
        if s['up']<.90 or not .07<s['z']<.18:out='unstable';break
        stable=stable+1 if quiet else 0
        if settled is None and stable>=6:
            settled=i+1;origin=xy.copy()
        if settled is not None:
            slip=max(slip,float(np.linalg.norm(xy-origin)))
            if i+1>=settled+50:
                out='held' if slip<=.02 and stable>=6 and peak<=.08 else 'drift_or_motion';break
    return dict(mode=mode,result=out,peak_cm=round(peak*100,2),post_cm=round(slip*100,2),settle_s=None if settled is None else settled*.02,min_up=round(up,4),feet=feet)

