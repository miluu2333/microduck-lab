"""Sensor-in-the-loop integration. Navigation/actuation still uses the known course."""
import argparse,json,math
from pathlib import Path
import cv2,numpy as np
from contracts import Station,Reading,Frame
from depth_frame import Calibration,assess
from physical_field import PhysicsField
from sensor_scene import Rig,PORTS,build,decode_sign
from demo import export
from search import Search,red_center

class SensorField(PhysicsField):
    def __init__(self,out,model):
        super().__init__(model=model);self.rig=Rig(self.body.m,self.body.d);self.out=out;self.records=[];self.last_sign=None
    def turn_rate(self,error):
        return math.copysign(min(.65,max(.35,1.6*abs(error))),error)
    def photo(self,name,rgb):
        cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))[1].tofile(str(self.out/(name+'.png')))
    def center_range(self,port):
        depth=self.rig.image(self.x,self.y,.24,PORTS[port],depth=True);return float(np.quantile(depth[63:81,84:108],.2))
    def scan(self):
        im=self.rig.image(self.x,self.y,.29,up=True);sign=decode_sign(im);self.last_sign=sign
        self.photo('sign-'+str(self.steps),im);exits={};ranges={}
        for p in PORTS:
            distance=self.center_range(p);ranges[p]=round(distance,3)
            valid=math.isfinite(distance) and .02<distance<4
            exits[p]=Reading(self.dseq,0,valid,True,.34 if distance>.52 else 0.,distance)
        self.records.append(dict(steps=self.steps,sign=sign,ranges=ranges));return Station(sign if self.settled and not self.fail else None,exits)
    def next_depth(self,port):
        self.dseq+=1;h=.20;pit=.75;d=self.rig.image(self.x,self.y,h,PORTS[port],pit,depth=True);f=72/math.tan(math.radians(38));r=assess((1000*d[::2,::2]).tolist(),Calibration(f/2,f/2,95.5/2,71.5/2,h,pit),self.dseq,0.)
        if r.state()!='clear':
            np.save(self.out/f'range-{self.dseq}.npy',d);self.records.append(dict(x=self.x,y=self.y,range_min=float(d.min()),range_max=float(d.max())))
        if self.fail:r=Reading(self.dseq,0,False,False,0,0)
        self.last=(port,r);self.records.append(dict(step=self.steps,depth=self.dseq,port=port,state=r.state()));return r
    def frame(self):
        if self.fail or not self.settled:return None
        # Consecutive verification captures must not reuse a frozen physics timestamp.
        self.step('pose');self.stop();self.fseq+=1
        if self.fail or not self.settled:return None
        views=[];direction=None
        for p,yaw in PORTS.items():
            rgb=self.rig.image(self.x,self.y,.24,yaw);d=self.rig.image(self.x,self.y,.24,yaw,depth=True)
            # Keep raw images for evidence. Only nearby objects can certify this scan.
            mask=(d>.50)|~np.isfinite(d);view=rgb.copy();gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);view[mask]=gray[mask,None]
            views.append(view)
            if red_center(view.tobytes(),192,144) is not None:
                self.photo(f'candidate-{self.fseq}-{p}',rgb);direction=p;break
        if direction is not None:output=views[-1]
        else:
            # A dark sector cannot certify a negative scan in all directions.
            output=min(views,key=lambda im:np.mean((im[:,:,1]>=12)&(im[:,:,1]<=245)))
        self.records.append(dict(rgb=self.fseq,t=self.body.d.time,step=self.steps,near_candidate=direction));return Frame(self.fseq,0.,192,144,output.tobytes())

def run(case,out):
    out.mkdir(parents=True,exist_ok=False);field=SensorField(out,build(target={'target_A':'A','target_B':'B'}.get(case),hidden='J1' if case=='hidden_sign' else None,obstacle=case=='barrier',dark=case=='unlit'));solver=Search(field,leg_limit=100,step_limit=500)
    try:
        result=solver.run();result.update(source='MuJoCo rendered RGB/depth and physics; oracle path follower',scenario=case,settled=field.settled,fault=field.fail,sim_seconds=field.body.d.time)
        if field.fail or not field.settled:result.update(status='incomplete',reason=field.fail or 'did_not_settle')
        export(out,result,solver.evidence);(out/'observations.json').write_text(json.dumps(field.records,indent=2));return result
    finally:field.rig.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scenario',choices=['target_A','target_B','absent','hidden_sign','barrier','unlit']);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=run(a.scenario,a.out);print({k:r[k] for k in ('scenario','status','reason','steps','checked','fault')})
