from pathlib import Path
import sys,numpy as np,json
sys.path.insert(0,str(Path.cwd().parents[4]/'15_双形态具身控制'))
from locomotion import Locomotion,DT
import mujoco as mj
from locomotion import _scene
results={}
for form in ['walk','roll']:
 b=Locomotion(form)
 m=b.m;d=b.d
 check=[]
 for i in range(m.ngeom):
  body=m.body(m.geom_bodyid[i]).name
  if not body.startswith(('yaw2roll','hip_','upper_leg','leg','ankle','tire','bearing_roll')):continue
  c,r=m.geom_aabb[i].reshape(2,3)
  check.append((i,body,c.copy(),r.copy()))
 print(form,len(check))
 groups={str(i):([-80,-15,69],[-i,15,147]) for i in [28,32,36,38,40,42,44,46,48,50]}|{str(i):([-54,-16,i],[-22,16,150]) for i in [78,80,82,84,86,88]}|{str(i):([-86,-39,i],[-54,39,i+36]) for i in [95,100,105,110,115]}
 samples={k:[] for k in groups}
 spec=_scene(form)
 for k,(lo,hi) in groups.items():
  spec.body('trunk_base').add_geom(name='budget_'+k,type=mj.mjtGeom.mjGEOM_BOX,size=(np.array(hi)-lo)/2000,pos=(np.array(hi)+lo)/2000-[0,0,.12],mass=0.,contype=0,conaffinity=0)
 q=spec.compile();e=mj.MjData(q)
 valid=[i for i in range(q.ngeom) if q.body(q.geom_bodyid[i]).name.startswith(('yaw2roll','hip_','upper_leg','leg','ankle','tire','bearing_roll'))]
 assert len(valid)==len(check) and q.nq==m.nq
 for j in range(300):
  b.step(.08 if j<175 else .04,0,.0 if j<175 else .32)
  if b.fallen:break
  e.qpos[:]=d.qpos
  mj.mj_forward(q,e)
  for k in groups:
   a=q.geom('budget_'+k).id
   dist,p=min((mj.mj_geomDistance(q,e,a,i,.12,None)*1000,i) for i in valid)
   samples[k].append((round(float(dist),3),j,q.body(q.geom_bodyid[p]).name,p))
 results[form]=dict(frames=len(next(iter(samples.values()))),fallen=bool(b.fallen),checks=len(check),minimum_mm_frame_body_geom={k:min(v) if v else None for k,v in samples.items()},contact_frames={k:sum(q[0]<=0 for q in v) for k,v in samples.items()})
 print([(k,v[0]) for k,v in results[form]['minimum_mm_frame_body_geom'].items()]);b.close()
Path('test.json').write_text(json.dumps(results,indent=2))
