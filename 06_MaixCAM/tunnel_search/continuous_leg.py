"""One physical state from S to J1. Ideal corridor sensors; mounted endpoint checks."""
import argparse,json,math
from pathlib import Path
import mujoco as mj,numpy as np
from mount_bench import Bench
from local_field import LocalField
from scan_strategy import scan_live
from station_check import MODE
from station_adjust import sequence
from brake_controller import stop
from physical_field import POI

class OpeningField(LocalField):
    """Use depth + IMU corridor controller, never request an overhead RGB view."""
    def tag_offset(self):return None,0.,0.

def run(out,barrier=False,brake_mode="zero20",*,opening=False,hide_destination=False,opening_samples=4):
    if not isinstance(opening_samples,int) or opening_samples<1:raise ValueError('opening_samples must be positive')
    out.mkdir(parents=True,exist_ok=False);cam=Bench(None,obstacle=barrier);f=(OpeningField if opening else LocalField)(out,cam.m);b=f.body;cam.d=b.d;live=b.d;events=[]
    def mark(name,**data):events.append(dict(event=name,tick=len(b.log),**data))
    def finish(reason):
        ts=np.array([r['t'] for r in b.log]);poses=np.asarray(b.poses);r=dict(reason=reason,barrier=barrier,steps=f.steps,events=events,seconds=b.d.time,same_data=b.d is live and cam.d is live,continuous=bool(np.allclose(ts,np.arange(1,len(ts)+1)*.02,atol=1e-8,rtol=0)),end_error_cm=round(100*math.dist(b.d.qpos[:2],POI['J1']),3));(out/'result.json').write_text(json.dumps(r,indent=2));(out/'steps.json').write_text(json.dumps(f.receipts,indent=2));np.savez_compressed(out/'trajectory.npz',qpos=poses,time=ts,mode=[v['kind'] for v in b.log]);return r
    try:
        if opening:
            depth_view=f.rig.image
            def depth_only(x,y,z,yaw=0.,pitch=0.,up=False,depth=False):
                if up or not depth:raise AssertionError('opening mode forbids ideal RGB/upward views')
                return depth_view(x,y,z,yaw,pitch,up,depth)
            f.rig.image=depth_only
            mark('opening_config',samples=opening_samples,min_side_m=.9,hide_destination=hide_destination)
        if hide_destination:
            for i in range(b.m.ngeom):
                k=b.m.geom(i).name or ''
                if k=='plateJ1' or k.startswith('tag1_'):b.m.geom_group[i]=5
        start=out/'S';start.mkdir();r=sequence(start,cam,b,'S');mark('start_check',result=r)
        if r!='visual_arrival':return finish('start_'+r)
        dep=out/'departure';dep.mkdir();s=b.sample();view=scan_live(dep,cam,b,MODE,s['x'],s['y'],s['heading'],[('down',-20,25,0)])[-1];mark('departure_depth',state=view['clearance'])
        if view['reason']!='ready' or view['clearance']!='clear':return finish('departure_not_clear')
        # Propagate the same IMU history through the stationary phase. No pose reset.
        for row in b.log:mj.mju_quatIntegrate(f.att,np.asarray(row['gyro_avg']),.02)
        w,x,y,z=f.att;f.heading=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z));f.x,f.y=b.sample()['x'],b.sample()['y'];f.last_sign='S';mask=b.m.geom_bodyid!=0;groups=b.m.geom_group[mask].copy();b.m.geom_group[mask]=4
        reason='step_limit';wide=0
        try:
            for i in range(65):
                ticket=f.next_depth('N');mark('corridor_depth',state=ticket.state(),step=f.steps)
                if ticket.state()!='clear':reason='corridor_'+ticket.state();break
                a=f.advance_one('N',ticket.seq)
                if f.fail or not a.moved:reason=f.fail or 'no_step';break
                if opening:
                    obs=f.receipts[-1];wide=wide+1 if all(math.isfinite(obs[k]) and .9<obs[k]<4 for k in ('left','right')) else 0
                    if wide>=opening_samples:reason='opening_probe';break
                if a.arrived:
                    reason='junction_trigger' if f.receipts[-1]['observed']=='J1' else 'unexpected_marker';break
        finally:b.m.geom_group[mask]=groups
        mark(reason);halt=stop(b,brake_mode);mark('stop',**halt)
        if halt['result']!='held':return finish('stop_'+halt['result'])
        if reason not in ('junction_trigger','opening_probe'):return finish(reason)
        dest=out/'J1';dest.mkdir();r=sequence(dest,cam,b,'J1');mark('end_check',result=r);return finish(r)
    finally:f.rig.close();cam.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--barrier',action='store_true');p.add_argument('--brake',choices=['baseline','zero4','zero10','zero20'],default='zero20');p.add_argument('--opening',action='store_true');p.add_argument('--hide-destination',action='store_true');a=p.parse_args();r=run(a.out,a.barrier,a.brake,opening=a.opening,hide_destination=a.hide_destination);print(r['reason'],r['steps'],r['end_error_cm']);raise SystemExit(0 if r['reason']==('corridor_blocked' if a.barrier else 'visual_arrival') else 2)
