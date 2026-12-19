from contact_odom import *
import mujoco as mj
P=Path(__file__).resolve().parent;m=mj.MjModel.from_xml_path(str(P.parent/'microduck_maixcam.xml'));d=mj.MjData(m);o=Odometry();worst=0.
for row in np.load(P.parent/'guided_239.npy')[::10,1]:
 d.qpos[:]=row;mj.mj_kinematics(m,d)
 for side,(chain,pts) in zip(('left','right'),o.legs):
  r=d.body('trunk_base').xmat.reshape(3,3);p=d.body('trunk_base').xpos.copy()
  for name,v,r0,k,kk in chain:
   a=row[m.joint(name).qposadr[0]];p=p+r@v;r=r@r0@(np.eye(3)+math.sin(a)*k+(1-math.cos(a))*kk)
  b=d.body('ankle_'+side);worst=max(worst,np.linalg.norm(pts@r.T+p-(pts@b.xmat.reshape(3,3).T+b.xpos),axis=1).max())
print('FK max point error (m):',worst);assert worst<1e-6
