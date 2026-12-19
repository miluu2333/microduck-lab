"""Paired head scan strategies. Free base and physical contacts throughout."""
import argparse,json,math
from pathlib import Path
from support_hold import SupportHold
from joint_stance import JointStance
from edge_gaze import reframe
from balanced_stance import BalancedStance
import cv2,numpy as np,mujoco as mj
from physical_body import Body
from mount_bench import Bench,JOINTS

def wrap(x):return math.atan2(math.sin(x),math.cos(x))
SEQUENCE=[('ahead',20,20,0),('up',50,-55,0),('down',-20,25,0),('left',20,20,90),('center',20,20,0),('right',20,20,-90),('return',20,20,0)]

def scan(folder,mode,station='S',target='B',dark=False,offset=(0.,0.),yaw_deg=0,sequence=None):
    folder.mkdir(parents=True,exist_ok=False);bench=Bench(target,True,dark);body=Body(bench.m);bench.d=body.d;x,y,az=(0,0,0) if station=='S' else (1.2,-1.1,-math.pi/2);x+=offset[0];y+=offset[1];az+=math.radians(yaw_deg)
    body.d.qpos[:2]=[x,y];body.d.qpos[3:7]=[math.cos(az/2),0,0,math.sin(az/2)];mj.mj_forward(body.m,body.d)
    try:return scan_live(folder,bench,body,mode,x,y,az,sequence)
    finally:bench.close()

def scan_live(folder,bench,body,mode,x,y,az,sequence=None,retry_marker=False,on_view=None,lateral_retry=False,edge_retry=False,on_tick=None,world_yaw=False,verify_scale3=False,edge_scale3=False):
    """Use the caller's live dynamics; only scan() initializes the fixture."""
    assert bench.d is body.d and bench.m is body.m
    ref=body.d.qpos[bench.addr].copy();drive=ref.copy();trim=np.zeros(4);rows=[];legs=None;peak=0;worst_up=1;delta=math.radians(.8);vel=[body.m.joint(n).dofadr[0] for n in JOINTS];leg_idx=np.r_[0:5,9:14];side=False;support=None
    if mode.startswith("joint-"):
        kp,kd=map(float,mode.split("-")[1:]);support=JointStance(body,kp,kd)
    if mode.startswith("balance-"):
        support=BalancedStance(body,*map(float,mode.split("-")[1:]))
    def monitor(s):
        nonlocal peak,worst_up
        if on_tick is not None:on_tick(body,s)
        peak=max(peak,math.hypot(s['x']-x,s['y']-y));worst_up=min(worst_up,s['up']);return peak<=.08 and worst_up>=.90 and .07<s['z']<.18
    pending=list(SEQUENCE if sequence is None else sequence)
    edge_count=0
    while pending:
        entry=pending.pop(0);name,n,p,direction=entry[:4];required=entry[4] if len(entry)==5 else 5
        side=side or name=='left';start=body.d.time;reason='timeout';steady=0
        # Test body-assisted scan in two phases, keeping prior correction state separate.
        if side and mode.startswith('split'):
            bgoal=az+math.radians(direction*(2/3 if mode=="split" else float(mode.split(":")[1])))
            for _ in range(350):
                e=wrap(bgoal-body.sample()['heading']);s=body.tick('pose',wz=0 if abs(e)<.06 else math.copysign(min(.6,max(.35,abs(e)*1.5)),e))
                if not monitor(s):reason='unstable';break
                steady=steady+1 if abs(e)<.10 and all(s['feet']) else 0
                if steady>=6:break
            ref=body.d.qpos[bench.addr].copy();drive=ref.copy();trim.fill(0)
        steady=0
        if side and mode.startswith('hold') and legs is None:legs=body.zero[leg_idx].copy() if mode=='hold-neutral' else body.d.ctrl[leg_idx].copy()
        if ((side and mode=='gravity') or mode=='wrench') and support is None:support=SupportHold(body,mode=='wrench')
        for i in range(420):
            if reason=='unstable':break
            yaw=math.degrees(wrap(az+math.radians(direction)-body.sample()['heading'])) if side or world_yaw else (direction if name.startswith('up') else 0.);goal=np.deg2rad([n,p,np.clip(yaw,-150,150),0]);ref+=np.clip(goal-ref,-delta,delta);trim=np.clip(trim+.032*(ref-body.d.qpos[bench.addr]),-.32,.32);want=np.clip(ref+trim,bench.limits[:,0],bench.limits[:,1]);drive+=np.clip(want-drive,-delta,delta);s=body.tick('pose',head_targets=drive,head_command=ref-body.zero[5:9],stand_ref=support.targets() if support else legs)
            if not monitor(s):reason='unstable';break
            axis=-body.d.cam_xmat[bench.cam].reshape(3,3)[:,2];err=wrap(math.atan2(axis[1],axis[0])-az-math.radians(direction));good=max(abs(goal-body.d.qpos[bench.addr]))<math.radians(5) and all(s['feet']) and max(abs(body.d.qvel[vel]))<.35 and ((name.startswith('up') or name=='down') or abs(err)<math.radians(8));steady=steady+1 if good else 0
            if steady>=required:reason='ready';break
        extra=(verify_scale3 and name.startswith('up_verify')) or (edge_scale3 and name.startswith(('up_edge','up_verify_edge'))) or name.startswith('up_lost_')
        im,r=bench.capture(extra_scale=True) if extra else bench.capture()
        cv2.imencode('.png',cv2.cvtColor(im,cv2.COLOR_RGB2BGR))[1].tofile(str(folder/(name+'.png')));rows.append(dict(view=name,reason=reason,max_drift_cm=round(100*peak,2),min_up=round(worst_up,4),elapsed=round(body.d.time-start,2),**r));
        if on_view is not None:
            request=on_view(rows[-1],im)
            if request==('floor_next',) and reason=='ready' and name.startswith('up'):
                floor_view=next((v for v in pending if v[0]=='down'),None)
                if floor_view is not None:pending[:]=[floor_view]
                continue
            if isinstance(request,tuple) and request[0]=='center_corners' and reason=='ready':
                pending.insert(0,(request[1],n,float(np.clip(p+request[2],-55,-28)),
                                  float(np.clip(direction+request[3],-26,26)),10))
                continue
            if isinstance(request,tuple) and request[0] in ('recover','verify') and reason=='ready':
                hint=reframe(im,n,p,direction) if request[0]=='recover' else None
                if hint:rows[-1]['recovery_hint']=hint
                pending.insert(0,(request[1],n,hint['pitch'] if hint else p,hint['yaw'] if hint else direction,10));continue
            if request=='confirm' and reason=='ready':
                pending.insert(0,('up_confirm',n,p,direction,50));continue
            if request is True:break
        if reason!='ready':break
        if retry_marker and not r['near_sign']:
            if name=='up':pending.insert(0,('up_retry1',44,-47,0))
            elif name=='up_retry1':pending.insert(0,('up_retry2',36,-39,0))
            elif lateral_retry and name=='up_retry2':pending.insert(0,('up_left',39,-42,12))
            elif lateral_retry and name=='up_left':pending.insert(0,('up_right',39,-42,-12))
            elif lateral_retry and name=='up_right':pending.insert(0,('up_diagonal',37,-40,6))
            elif edge_retry and (name=='up_diagonal' or name.startswith('up_edge')) and edge_count<4:
                hint=reframe(im,n,p,direction);rows[-1]['edge_hint']=hint
                if hint:
                    edge_count+=1;pending.insert(0,(f'up_edge{edge_count}',hint['neck'],hint['pitch'],hint['yaw'],15))
    (folder/'views.json').write_text(json.dumps(rows,indent=2));return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--modes',nargs='+',default=['split','hold-neutral','hold-snapshot']);a=p.parse_args();
    for mode in a.modes:
        rows=scan(a.out/mode,mode);print(mode,[(r['view'],r['reason'],r['max_drift_cm'],r['near_sign']) for r in rows],flush=True)
