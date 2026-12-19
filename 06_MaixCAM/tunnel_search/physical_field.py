"""Hybrid integration rig: actual rigid-body displacement/contact; fixture perception.
Field ports N/E map to world +X/-Y. The planner never sees POIs or a world pose.
"""
import argparse,json,math
from time import sleep,monotonic
from pathlib import Path
from contracts import Ack,Reading,Station,HEADINGS,Frame
import numpy as np
from physical_body import Body
from sim_field import SimField, GRAPH
from search import Search
from demo import export

POI={'S':(0.,0.),'J1':(1.2,0.),'A':(1.2,1.3),'B':(1.2,-1.1)}
def angle(a):return math.atan2(math.sin(a),math.cos(a))
class PhysicsField(SimField):
    def __init__(self,scenario='target',cancel=lambda:False,model=None):
        super().__init__(scenario);self.body=Body(model);self.cancel=cancel;self.fail=None;self.dest=None;self.receipts=[];self.last_foot=None;self.settled=False
        self.paced=False;self.clock_start=None;self.interrupt=None
        self.air=[0,0];self.armed=[False,False];self.contact_count=[0,0]
    def step(self,kind,vx=0.,wz=0.):
        if self.paced:
            if self.clock_start is None:self.clock_start=monotonic()
            sleep(max(0,self.clock_start+self.body.d.time-monotonic()))
        s=self.body.tick(kind,vx,wz);self.x,self.y=s['x'],s['y'];self.settled=False
        if s['up']<.90 or not .07<s['z']<.18:self.fail='unstable_body'
        landed=[]
        for i,contact in enumerate(s['feet']):
            if contact:
                self.contact_count[i]+=1
                if self.armed[i] and self.contact_count[i]>=2:
                    landed.append(i);self.armed[i]=False
                self.air[i]=0
            else:
                self.contact_count[i]=0;self.air[i]+=1
                if self.air[i]>=2:self.armed[i]=True
        return s,landed
    def stop(self):
        super().stop()
        if self.settled:return
        stable=0
        for _ in range(75):
            s,_=self.step('pose');speed=math.hypot(*self.body.d.qvel[:2]);stable=stable+1 if all(s['feet']) and speed<.06 and abs(self.body.d.qvel[5])<.3 else 0
            if stable>=6:self.settled=True;break
        if not self.settled:self.fail=self.fail or 'did_not_settle'
    def scan(self):
        # Explicit oracle for numbered signs, radius is in simulation metres.
        nearest=min(POI,key=lambda k:math.dist(POI[k],(self.x,self.y)))
        if self.fail or not self.settled or math.dist(POI[nearest],(self.x,self.y))>.14 or self.node!=nearest:
            return Station(None,{})
        return super().scan()
    def next_depth(self,port):
        if self.fail:
            self.dseq+=1;return Reading(self.dseq,0,False,False,0,0)
        return super().next_depth(port)
    def frame(self):
        if not self.settled or self.fail:return None
        return super().frame()
    def interrupted(self):
        self.interrupt=self.body.sample()
        return Ack(False,False,self.x,self.y)
    def turn_rate(self,error):
        return max(-.65,min(.65,1.6*error))
    def advance_one(self,port,depth_seq):
        prev,self.last=self.last,None
        def fail(reason):self.fail=self.fail or reason;return Ack(False,False,self.x,self.y)
        if not prev or prev[0]!=port or prev[1].seq!=depth_seq or prev[1].state()!='clear':return fail('invalid_depth_ticket')
        if self.motion is None:
            if port not in GRAPH[self.node]:return fail('unknown_exit')
            self.dest=GRAPH[self.node][port][0];self.motion=port
        if port!=self.motion:return fail('port_changed')
        gx,gy=POI[self.dest];sx,sy=POI[self.node];length=math.hypot(gx-sx,gy-sy);ux,uy=(gx-sx)/length,(gy-sy)/length
        def geometry():
            cross=(self.x-sx)*(-uy)+(self.y-sy)*ux
            along=(self.x-sx)*ux+(self.y-sy)*uy
            # Steer toward a lookahead on this finite segment, never beyond its end.
            return cross,math.atan2(uy,ux)-math.atan2(cross,max(.045,min(.18,length-along)))
        cross,desired=geometry();s=self.body.sample();error=angle(desired-s['heading'])
        if abs(error)>.48:
            for i in range(450):
                if self.cancel() or self.fail:return self.interrupted() if not self.fail else fail(self.fail)
                s,_=self.step('pose',0,self.turn_rate(error));cross,desired=geometry();error=angle(desired-s['heading'])
                if abs(error)<.10:break
            else:return fail('turn_timeout')
        start=(self.x,self.y);start_time=s['t'];self.last_foot=None if self.steps==0 else self.last_foot
        for _ in range(90):
            if self.cancel() or self.fail:return self.interrupted() if not self.fail else fail(self.fail)
            cross,desired=geometry()
            if (self.x-gx)*ux+(self.y-gy)*uy>.045:return fail('missed_checkpoint')
            if abs(cross)>.18:return fail('outside_test_lane')
            error=angle(desired-s['heading']);s,landing=self.step('walk',.18,max(-.7,min(.7,2.4*error)))
            if self.fail:return fail(self.fail)
            forward=(self.x-start[0])*ux+(self.y-start[1])*uy
            for foot in landing:
                if foot==self.last_foot or forward<.006:continue
                self.last_foot=foot;self.steps+=1;arrived=math.dist((self.x,self.y),(gx,gy))<=.085
                self.receipts.append(dict(step=self.steps,from_node=self.node,to=self.dest,foot=['L','R'][foot],dt=s['t']-start_time,forward_m=forward,x=self.x,y=self.y,arrived=arrived,depth_seq=depth_seq))
                if arrived:self.motion=None;self.node=self.dest
                return Ack(True,arrived,self.x,self.y)
        return fail('no_confirmed_touchdown')

def execute(case,out,abort=lambda:False,paced=False):
    out.mkdir(parents=True,exist_ok=True)
    field=PhysicsField(case,cancel=abort);field.paced=paced
    solver=Search(field,leg_limit=100,step_limit=500,cancelled=lambda:abort() or (case=='cancel' and field.steps>=5));r=solver.run()
    r.update(source='MuJoCo CPU / ONNX / XML actuator / fixture RGB and depth',scenario=case,route_basis='trunk world XY at confirmed touchdowns',reason_detail=field.fail,physical_ticks=len(field.body.log),sim_seconds=field.body.d.time,settled=field.settled,stop_calls=field.stops,interrupt=field.interrupt,final_body=field.body.sample())
    if field.fail or not field.settled:
        r.update(status='incomplete',reason=field.fail or 'did_not_settle');r['events'][-1].update(status=r['status'],reason=r['reason'])
    np.save(out/'qpos.npy',np.asarray(field.body.poses),allow_pickle=False)
    (out/'touchdowns.json').write_text(json.dumps(field.receipts,indent=2));(out/'physics.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in field.body.log));return r,solver.evidence

def session_engine(case,out,abort):return execute(case,out,abort,paced=True)

def run(case,out):
    if out.exists():raise FileExistsError(out)
    r,evidence=execute(case,out);export(out,r,evidence);return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--scenario',default='target',choices=('target','absent','blocked','depth_lost','depth_replayed','bad_marker','dark_rgb','cancel'));a=p.parse_args();r=run(a.scenario,a.out);print({k:r[k] for k in ('status','reason','reason_detail','steps','sim_seconds','settled')})
