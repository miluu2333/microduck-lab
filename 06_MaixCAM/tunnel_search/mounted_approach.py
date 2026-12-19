"""Mounted-RGB short approach; never consumes world pose for marker tracking."""
import argparse,json,math
from pathlib import Path
import cv2,numpy as np,mujoco as mj
from physical_body import Body
from brake_controller import stop
from mount_bench import Bench,mounted_tag
from scan_strategy import scan_live
from station_check import MODE,VIEWS

def marker(im,fovy):
    code,p=mounted_tag(im,close_view=True)
    if not code:return None
    h,w=im.shape[:2];f=h/2/math.tan(math.radians(fovy/2));K=np.array([[f,0,(w-1)/2],[0,f,(h-1)/2],[0,0,1.]])
    a=.162/2;obj=np.array([[-a,a,0],[a,a,0],[a,-a,0],[-a,-a,0]])
    ok,rv,t=cv2.solvePnP(obj,p.astype(float),K,None,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or t[2,0]<=0:return None
    repro,_=cv2.projectPoints(obj,rv,t,K,None);err=float(np.max(np.linalg.norm(repro.reshape(4,2)-p,axis=1)));pos=(-cv2.Rodrigues(rv)[0].T@t).ravel()
    if err>2. or not np.isfinite(pos).all():return None
    return dict(code=code,range_xy=round(float(np.linalg.norm(pos[:2])),4),u=float(p[:,0].mean()),v=float(p[:,1].mean()),reprojection_px=round(err,2))

def trial(out,case,start=-.23,y=0.,*,near=.175,leg_gaze=True,track=False,brake_mode=None,fault_tick=12,after_settle=None,after_loss=None,initial_yaw=0.,expected_id=None,walking_fixture=None):
    out.mkdir(parents=True,exist_ok=False);cam=Bench(None,dark=case=='unlit');b=Body(cam.m);cam.d=b.d;b.d.qpos[:2]=[start,y];b.d.qpos[3:7]=[math.cos(initial_yaw/2),0,0,math.sin(initial_yaw/2)];mj.mj_forward(b.m,b.d)
    ref=b.d.qpos[cam.addr].copy();trim=np.zeros(4);rows=[];marks=[];code=None;walk_ticks=0
    def mark(event):marks.append(dict(event=event,tick=len(b.log),**b.sample()))
    def save(name,img):cv2.imencode('.png',cv2.cvtColor(img,cv2.COLOR_RGB2BGR))[1].tofile(str(out/(name+'.png')))
    def sample():
        cam.renderer.update_scene(b.d,camera=cam.cam,scene_option=cam.opt);img=cam.renderer.render().copy();m=marker(img,cam.m.cam_fovy[cam.cam]);rows.append(dict(tick=len(b.log),obs=m));return m,img
    def tick(walk,steer=0.):
        goal=np.deg2rad([35,-36+aim,0,0]);ref[:]+=np.clip(goal-ref,-.014,.014);trim[:]=np.clip(trim+.032*(ref-b.d.qpos[cam.addr]),-.32,.32);s=b.tick('walk' if walk else 'pose',.15 if walk else 0.,steer if walk else 0.,head_command=ref-b.zero[5:9] if not walk or leg_gaze else None,head_targets=np.clip(ref+trim,*cam.limits.T),walking_gaze=walk);return s['up']>=.90 and .07<s['z']<.18
    def finish(reason):
        mark('end');r=dict(reason=reason,case=case,expected_id=expected_id,walk_ticks=walk_ticks,events=marks,frames=rows);(out/'result.json').write_text(json.dumps(r,indent=2));np.savez_compressed(out/'trajectory.npz',qpos=b.poses,time=[s['t'] for s in b.log],mode=[s['kind'] for s in b.log]);return r
    try:
        aim=0.;streak=0;mark('acquire')
        for i in range(160):
            if not tick(False):return finish('aim_unstable')
            if i<100 or i%3:continue
            m,img=sample();streak=streak+1 if m and m['code']==code else int(bool(m));code=m['code'] if m else None
            if m and expected_id is not None and m['code']!=expected_id:
                save('conflict',img);return finish('unexpected_marker')
            if streak>=2:save('lock',img);break
        else:return finish('never_acquired')
        mark('locked');lost=0;close=0;cause='walk_limit';steer=0.
        for i in range(65):
            if walking_fixture is not None and walking_fixture(i,cam,b):mark('fixture_changed')
            if case=='tag_hidden' and i==fault_tick:
                for g in range(cam.m.ngeom):
                    name=cam.m.geom(g).name or ''
                    if name=='plateS' or name.startswith('tag0_'):cam.m.geom_group[g]=5
                mark('tag_hidden')
            if case=='occluded' and i==fault_tick:
                cam.m.light_diffuse[:]=0;cam.m.light_ambient[:]=0;cam.m.light_specular[:]=0;cam.m.vis.headlight.active=0;mark('blackout')
            if not tick(True,steer):return finish('walking_unstable')
            walk_ticks+=1
            if i%2:continue
            m,img=sample();good=m and m['code']==code;lost=0 if good else lost+1;close=close+1 if good and m['range_xy']<near else 0
            if m and expected_id is not None and m['code']!=expected_id:
                cause='unexpected_marker';save('conflict',img);break
            if track and good:aim=float(np.clip(aim+.04*(m['v']-71.5),-18,8))
            if good:steer=float(np.clip(-(m['u']-95.5)*.004,-.35,.35))
            if close>=2 or lost>=3:
                cause='proximity' if close>=2 else 'lost_marker';save('brake',img);break
        mark('brake_'+cause);stable=0
        if brake_mode:
            audit=stop(b,brake_mode);(out/'brake.json').write_text(json.dumps(audit,indent=2));s=b.sample()
            if audit['result']!='held':return finish('brake_'+audit['result'])
        else:
            for _ in range(100):
                s=b.tick('pose');stable=stable+1 if all(s['feet']) and np.linalg.norm(b.d.qvel[:2])<.06 and abs(b.d.qvel[5])<.3 else 0
                if s['up']<.90 or not .07<s['z']<.18:return finish('brake_unstable')
                if stable>=6:break
            else:return finish('brake_timeout')
        mark('settled');
        if cause=='lost_marker' and brake_mode and after_loss is not None:
            return finish(after_loss(out,cam,b,code))
        if cause!='proximity':return finish(cause)
        if after_settle is not None:return finish(after_settle(out,cam,b,code))
        views=scan_live(out,cam,b,MODE,s['x'],s['y'],s['heading'],VIEWS,retry_marker=True);ok=len(views)>=7 and views[-1]['view']=='return' and all(v['reason']=='ready' for v in views) and {v['near_sign'] for v in views if v['view'].startswith('up') and v['near_sign']}=={code};return finish('marker_reconfirmed' if ok else 'station_unconfirmed')
    finally:cam.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--case',choices=['clear','occluded','tag_hidden','unlit'],default='clear');p.add_argument('--start',type=float,default=-.23);p.add_argument('--y',type=float,default=0.);a=p.parse_args();r=trial(a.out,a.case,a.start,a.y);print(r['reason'],r['walk_ticks'],[(e['event'],e['tick']) for e in r['events']]);raise SystemExit(0 if r['reason']=={'clear':'marker_reconfirmed','occluded':'lost_marker','tag_hidden':'lost_marker','unlit':'never_acquired'}[a.case] else 2)

