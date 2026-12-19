"""One bounded stationary recovery attempt after verified braking (simulation)."""
import argparse,json,math
from pathlib import Path
import numpy as np,mujoco as mj
from mounted_approach import trial
from station_adjust import localize,sequence
from station_check import MODE
from scan_strategy import scan_live
from brake_controller import stop

def recover(out,cam,b,expected,depth_ok=True,pulse=18,feedback=False):
    folder=out/'recover';folder.mkdir();events=[];pair=[];locked=False;conflict=False;last_view=''
    def log(kind,**more):
        events.append(dict(event=kind,tick=len(b.log),**more));(folder/'events.json').write_text(json.dumps(events,indent=2))
    def view(row,im):
        nonlocal locked,conflict,last_view
        name=row['view'];last_view=name
        if not name.startswith('up') or row['reason']!='ready':return
        e=localize(cam,b,im,horizontal=True);log('frame',view=name,estimate=e,decoded=row['sign'])
        if row['sign'] and row['sign']!=expected:conflict=True;return True
        if not e or e['code']!=expected:pair.clear();return
        if not (.02<e['forward']<.30 and abs(e['left'])<.095):pair.clear();return
        if name=='up_pair' and pair:
            if math.hypot(e['forward']-pair[0]['forward'],e['left']-pair[0]['left'])<.015:
                pair.append(e);locked=True;return True
            pair.clear();return
        pair[:]=[e];return ('verify','up_pair')
    s=b.sample();log('begin');rows=scan_live(folder,cam,b,MODE,s['x'],s['y'],s['heading'],[('up_acquire',35,-36,0),('up_center',32,-31,0),('up_leftward',35,-36,10),('up_rightward',35,-36,-10)],on_view=view)
    if conflict:return 'recovery_id_conflict'
    if not locked:return 'recovery_no_lock'
    log('locked',code=pair[-1]['code']);ground=folder/'ground';ground.mkdir();s=b.sample();r=scan_live(ground,cam,b,MODE,s['x'],s['y'],s['heading'],[('down',-20,25,0)])[-1];state=r['clearance'] if depth_ok else 'unknown';log('floor',state=state,ready=r['reason']=='ready')
    if r['reason']!='ready' or state!='clear':return 'recovery_floor_rejected'
    locked_tick=next(v['tick'] for v in events if v['event']=='locked');att=np.array([1.,0.,0.,0.])
    for row in b.log[locked_tick:]:mj.mju_quatIntegrate(att,np.asarray(row['gyro_avg']),.02)
    def yaw():
        w,x,y,z=att;return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    e=pair[-1];bearing=math.atan2(e['left'],e['forward']);steer=float(np.clip(2*math.atan2(e['left'],e['forward']),-.5,.5));log('pulse',count=pulse,steer=steer,feedback=feedback,initial_delta_yaw=yaw())
    for _ in range(pulse):
        if feedback:steer=float(np.clip(3.*(bearing-yaw())-.12*b.d.sensor('imu_ang_vel').data[2],-.6,.6))
        s=b.tick('walk',.13,steer);mj.mju_quatIntegrate(att,np.asarray(s['gyro_avg']),.02)
        if s['up']<.9 or not .07<s['z']<.18:return 'recovery_unstable'
    log('pulse_end',delta_yaw=yaw());a=stop(b,'zero20');log('stopped',audit=a)
    if a['result']!='held':return 'recovery_brake_'+a['result']
    return sequence(out,cam,b,expected)

def run(out,case='clear',depth_ok=True,x=-.24,y=.014,pulse=18,feedback=False):return trial(out,case,x,y,brake_mode='zero20',fault_tick=4,after_loss=lambda o,c,b,k:recover(o,c,b,k,depth_ok,pulse,feedback),after_settle=lambda o,c,b,k:sequence(o,c,b,k))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--case',choices=['clear','occluded','tag_hidden'],default='clear');p.add_argument('--no-depth',action='store_true');a=p.parse_args();r=run(a.out,a.case,not a.no_depth);print(r['reason'],r['events'][-1])
