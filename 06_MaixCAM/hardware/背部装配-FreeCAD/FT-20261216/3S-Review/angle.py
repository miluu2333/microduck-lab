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
 groups={}
 for angle in (12,14,16,18):
  for k,lo,hi in [('battery',[-34,-15,-77],[0,15,0]),('shoe',[-18,-14,-81],[3,14,-77]),('deck',[1,-14,-78],[5,14,-4]),('strap',[-36,-16.7,-58],[5,16.7,-48])]:
   groups[k+str(angle)]=(lo,hi)
 samples={k:[] for k in groups}
 spec=_scene(form)
 for k,(lo,hi) in groups.items():
  t=np.deg2rad(float(k[-2:]))
  rot=np.array([[np.cos(t),0,np.sin(t)],[0,1,0],[-np.sin(t),0,np.cos(t)]])
  spec.body('trunk_base').add_geom(name='budget_'+k,type=mj.mjtGeom.mjGEOM_BOX,size=(np.array(hi)-lo)/2000,quat=[np.cos(t/2),0,np.sin(t/2),0],pos=rot@(np.array(hi)+lo)/2000+[-.0283,0,.0254],mass=0.,contype=0,conaffinity=0)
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
Path('angle.json').write_text(json.dumps(results,indent=2))
