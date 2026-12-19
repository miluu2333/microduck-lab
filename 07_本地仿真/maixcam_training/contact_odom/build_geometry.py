"""Build runtime geometry from compiled MaixCAM MJCF (only this step needs MuJoCo)."""
from pathlib import Path
import mujoco as mj,numpy as np,json
P=Path(__file__).resolve().parent
m=mj.MjModel.from_xml_path(str(P.parent/'microduck_maixcam.xml'));d=mj.MjData(m);mj.mj_forward(m,d);out={}
for side in ('left','right'):
    chain=[]
    for suffix in ('hip_yaw','hip_roll','hip_pitch','knee','ankle'):
        name=side+'_'+suffix;j=m.joint(name);i=int(j.bodyid[0]);p=m.body_parentid[i];R=d.xmat[p].reshape(3,3).T
        assert np.allclose(j.pos,0) and m.qpos0[j.qposadr[0]]==0
        chain.append([name,(R@(d.xpos[i]-d.xpos[p])).tolist(),(R@d.xmat[i].reshape(3,3)).tolist(),j.axis.tolist()])
    g=m.geom(side+'_foot_collision').id;k=m.geom_dataid[g];v=m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k]+m.mesh_vertnum[k]];world=v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g];pts=[]
    for a in np.array_split(np.argsort(world[:,0]),4):
        for b in np.array_split(a[np.argsort(world[a,1])],4):pts.append(world[b[np.argmin(world[b,2])]])
    out[side]=dict(chain=chain,points=((np.array(pts)-d.xpos[i])@d.xmat[i].reshape(3,3)).tolist())
(P/'geometry.json').write_text(json.dumps(out))
