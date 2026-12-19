from pathlib import Path
import numpy as np, mujoco as mj, json, sys, struct
out=Path(sys.argv[1]); dst=out/'robot-parts'; dst.mkdir(exist_ok=True)
model=Path(r'D:\MicroDuck_models\microduck\robot_allcollisions.xml')
m=mj.MjModel.from_xml_path(str(model)); d=mj.MjData(m)
d.qpos[:]=0; d.qpos[:7]=[0,0,.12,1,0,0,0]
stance={'left_hip_roll':-.0873,'left_hip_pitch':-.4579,'left_knee':-.0049,'left_ankle':.453,'neck_pitch':.3491,'head_pitch':.3491,'right_hip_roll':.0873,'right_hip_pitch':.4579,'right_knee':.0049,'right_ankle':-.453}
for jn,q in stance.items():
 i=mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,jn)
 if i>=0:d.qpos[m.jnt_qposadr[i]]=q
mj.mj_forward(m,d)
HD=np.array([[-1,0,0,0],[0,0,1,.0077],[0,1,0,.0069],[0,0,0,1]])
infos=[]
def stl(out_path, tris):
 st=np.zeros(len(tris), dtype=[('norm','<f4',(3,)),('vert','<f4',(3,3)),('attr','<u2')]); st['vert']=tris
 with open(out_path,'wb') as f: f.write(bytes(80)+struct.pack('<I',len(tris))); f.write(st.tobytes())
for g, b in enumerate(m.geom_bodyid):
 if m.geom_group[g]!=2 or m.geom_dataid[g]<0: continue
 mid=m.geom_dataid[g]; mesh=mj.mj_id2name(m,mj.mjtObj.mjOBJ_MESH,mid); body=mj.mj_id2name(m,mj.mjtObj.mjOBJ_BODY,b)
 if mesh in ('elec_rpi_robot_hat_pcb','pcb__raspberry_pi_zero_2_w'): continue
 rot=d.geom_xmat[g].reshape(3,3); pos=d.geom_xpos[g]; transform=np.eye(4); transform[:3,:3]=rot; transform[:3,3]=pos
 V=m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]
 F=m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid]+m.mesh_facenum[mid]]
 T=(V[F]@rot.T+pos)*1000
 file=f'{g:03}-{mesh}.stl'; stl(dst/file,T)
 name='xl330' if mesh.lower().startswith('xl330') else mesh
 infos.append(dict(mesh=name,body=body,file=file,rgba=m.geom_rgba[g].tolist(),min=T.reshape(-1,3).min(0).tolist(),max=T.reshape(-1,3).max(0).tolist(),servo_xform=(transform@HD).tolist() if name=='xl330' else None))
(out/'robot-parts.json').write_text(json.dumps(infos,indent=2),encoding='utf-8')
for i in infos:
 if i['body'] in ('trunk_base','neck','jaw_soft') and i['mesh'] not in ('xl330','seeed_bearing__configuration__22x16x4','seeed_bearing__configuration_default'):
  print(i['mesh'],np.round(i['min'],1),np.round(i['max'],1))
print('geoms',len(infos),'servos',sum(i['mesh']=='xl330' for i in infos))
