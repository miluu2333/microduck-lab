"""Known initial compass, no waypoint controller. Truth XY only for optics and audit."""
import argparse,json,math
from pathlib import Path
import cv2,numpy as np,mujoco as mj
from contracts import Ack
from corridor_policy import wrap,correction,new_station
from sensor_field import SensorField
from sensor_scene import PORTS,build,decode_sign,DICTIONARY
from search import Search
from demo import export

class RelativeRig:
    # Sensor emulator uses physical heading only to implement a requested pan angle.
    def __init__(self,rig,owner):self.inner=rig;self.owner=owner
    def image(self,x,y,z,yaw=0.,pitch=0.,up=False,depth=False):
        pan=wrap(yaw-self.owner.heading);physical=self.owner.body.sample()['heading'];return self.inner.image(x,y,z,physical if up else physical+pan,pitch,up,depth)
    def close(self):self.inner.close()

class LocalField(SensorField):
    def __init__(self,out,model,bias=0.):
        super().__init__(out,model);self.att=np.array([1.,0.,0.,0.]);self.heading=0.;self.bias=bias;self.rig=RelativeRig(self.rig,self);self.departure=None;self.trim=0.
    def step(self,*args):
        before=self.body.d.sensor('imu_ang_vel').data.copy();s,landed=super().step(*args);omega=(before+self.body.d.sensor('imu_ang_vel').data)/2;omega[2]+=self.bias;mj.mju_quatIntegrate(self.att,omega,.02);w,x,y,z=self.att;self.heading=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z));return s,landed
    def tag_offset(self):
        rgb=self.rig.image(self.x,self.y,.29,up=True);sign=decode_sign(rgb)
        if sign:
            gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            corners,ids,_=cv2.aruco.ArucoDetector(DICTIONARY).detectMarkers(cv2.resize(gray,None,fx=2,fy=2))
            if ids is not None and len(ids)==1:
                c=corners[0].reshape(-1,2).mean(axis=0)/2;return sign,float(c[0]-95.5),float(c[1]-71.5)
        return None,0.,0.
    def advance_one(self,port,depth_seq):
        ticket,self.last=self.last,None
        def ack(ok=False,arr=False):return Ack(ok,arr,self.x,self.y) # audit trajectory only
        def fault(reason):self.fail=reason;return ack()
        if not ticket or ticket[0]!=port or ticket[1].seq!=depth_seq or ticket[1].state()!='clear':return fault('invalid_ticket')
        base=PORTS[port];err=wrap(base-self.heading)
        if self.departure is None:
            self.departure=self.last_sign;self.trim=0.
            if not self.departure:return fault('missing_departure')
            for i in range(450):
                if abs(err)<.10:break
                if self.cancel() or self.fail:return ack()
                self.step('pose',0,self.turn_rate(err));err=wrap(base-self.heading)
            else:return fault('turn_timeout')
            # Turning can translate the body. Invalidate the pre-turn clearance.
            if self.next_depth(port).state()!='clear':return fault('post_turn_not_clear')
            self.last=None
        keys=list(PORTS);idx=keys.index(port);left=self.center_range(keys[(idx-1)%4]);right=self.center_range(keys[(idx+1)%4]);bias=correction(left,right)
        if max(left,right)<.56:self.trim=max(-.44,min(.44,self.trim+.14*bias))
        desired=base+bias+self.trim
        seen,dx,dy=self.tag_offset()
        if new_station(self.departure,seen):desired=self.heading+max(-.65,min(.65,math.atan2(dy,max(5.,dx))))+self.trim
        for i in range(80):
            if self.cancel() or self.fail:return ack()
            s,landed=self.step('walk',.18,max(-.7,min(.7,2.4*wrap(desired-self.heading))))
            if self.fail:return ack()
            for foot in landed:
                if foot==self.last_foot:continue
                self.last_foot=foot;self.steps+=1;sign,dx,dy=self.tag_offset();arr=new_station(self.departure,sign) and math.hypot(dx,dy)<33.
                self.receipts.append(dict(step=self.steps,foot=foot,observed=sign,departure=self.departure,port=port,left=left,right=right,desired=desired,pixel_xy=[dx,dy],estimated_yaw=self.heading,audit_true_yaw=s['heading'],arrived=arr))
                if arr:self.departure=None
                return ack(True,arr)
        return fault('no_touchdown')

def run(case,out,bias=0.,layout=None):
    out.mkdir(parents=True,exist_ok=False);field=LocalField(out,build(target={'target_A':'A','target_B':'B'}.get(case),obstacle=case=='barrier',hidden='J1' if case=='hidden_sign' else None,dark=case=='unlit',**(layout or {})),bias);solver=Search(field,leg_limit=100,step_limit=500)
    try:
        r=solver.run();r.update(source='local gyro + side depth + touchdown + marker',case=case,settled=field.settled,fault=field.fail,sim_seconds=field.body.d.time,route_basis='truth for audit, not navigation')
        if field.fail or not field.settled:r.update(status='incomplete',reason=field.fail or 'did_not_settle')
        if r['status']=='found':
            hits=[v for v in field.records if v.get('near_candidate')][-2:]
            consistent=len(hits)==2 and hits[0]['step']==hits[1]['step']==r['steps'] and hits[0]['t']<hits[1]['t'] and hits[0]['near_candidate']==hits[1]['near_candidate']
            if not consistent:
                r.update(status='incomplete',reason='inconsistent_evidence');solver.evidence=None
            else:
                r['finding']=dict(last_verified_marker=field.last_sign,at_marker=r['reason']!='between_markers',travel_port=field.receipts[-1]['port'] if field.receipts else None,view_port=hits[-1]['near_candidate'],sim_time_s=hits[-1]['t'],frames=[f"candidate-{h['rgb']}-{h['near_candidate']}.png" for h in hits])
        export(out,r,solver.evidence);(out/'receipts.json').write_text(json.dumps(field.receipts,indent=2));(out/'observations.json').write_text(json.dumps(field.records,indent=2));return r
    finally:field.rig.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case',choices=['target_A','target_B','absent','barrier','hidden_sign','unlit']);p.add_argument('--out',required=True,type=Path);p.add_argument('--bias',type=float,default=0.);a=p.parse_args();r=run(a.case,a.out,a.bias);print({k:r[k] for k in ('case','status','reason','steps','checked','fault')})
