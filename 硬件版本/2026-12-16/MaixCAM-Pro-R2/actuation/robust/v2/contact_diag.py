"""Post-step foot contact diagnostic on the original ft walking model.
This is a fixed prefix, not a published lap. It never feeds the controller."""
from holdout2 import HERE
from feedback import host,np,projection
from options import OPTIONS
from bench_act import plant,PrecisionStop
from protocol import held_config
from delay import Delayed
from precision_lap import wrap
import mujoco as mj
import math,csv,json,argparse


def probe(label,mode,case='nw'):
    b=plant.make_plant('ft','walk')
    rows=[]
    try:
        cfg=held_config(case)
        c=PrecisionStop(b,profile='standard',**cfg)
        c.control=Delayed(host('walk',b.zero,b.names,OPTIONS[label]),mode,cfg['seed'])
        feet={b.m.geom(s+'_foot_collision').id:s for s in ['left','right']}
        ground=b.m.geom('floor').id
        for ix in range(4250):
            if c.done:break
            c.step()
            t,x,y,z,e,roll,pitch,yaw,vx,vy,home=c.trace[-1]
            s,theta=projection(x,y)
            if not (.55<s<1.80):continue
            # Sample contacts after original mj_forward at each 20-ms boundary.
            # A linearized contact-point velocity comes from the body Jacobian.
            stance=set()
            slip=[]
            for k in range(b.d.ncon):
                contact=b.d.contact[k]
                if ground not in contact.geom:continue
                foot_id=next((a for a in contact.geom if a in feet),None)
                if foot_id is None:continue
                force=np.zeros(6)
                mj.mj_contactForce(b.m,b.d,k,force)
                if force[0]<.01:continue
                stance.add(feet[foot_id])
                jp=np.zeros((3,b.m.nv))
                mj.mj_jac(b.m,b.d,jp,None,contact.pos,int(b.m.geom_bodyid[foot_id]))
                v=jp@b.d.qvel
                slip.append(1000*math.hypot(v[0],v[1]))
            rows.append(dict(t=t,s=s,e=e,heading_deg=math.degrees(wrap(theta-yaw)),
                         roll_deg=math.degrees(roll),nfeet=len(stance),points=len(slip),
                         mean_slip_mm_s=float(np.mean(slip)) if slip else 0.))
        if label=='w0':
            source=HERE.parent/'validation'/f'walk_walkhip2_{case}_{mode}.npz'
            with np.load(source) as ar:
                assert np.array_equal(ar['trace'][:len(c.trace)],np.asarray(c.trace))
    finally:b.close()
    folder=HERE/'contact'
    folder.mkdir(exist_ok=True)
    key=f'{label}_{case}_{mode}'
    with (folder/(key+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    result=[]
    for lo,hi in [(.70,.95),(1.10,1.30),(1.45,1.65)]:
        sub=[r for r in rows if lo<=r['s']<hi]
        a=lambda k:np.array([r[k] for r in sub])
        if not sub:continue
        slip=a('mean_slip_mm_s')[a('nfeet')>0]
        result.append(dict(arc=[lo,hi],samples=len(sub),mean_error_mm=a('e').mean(),
            max_error_mm=abs(a('e')).max(),mean_heading_deg=a('heading_deg').mean(),
            mean_double_support=np.mean(a('nfeet')==2),no_loaded_feet=np.mean(a('nfeet')==0),
            mean_contact_slip_mm_s=slip.mean() if len(slip) else None))
    (folder/(key+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(key,result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('labels',nargs='+')
    p.add_argument('--modes',nargs='+',default=['d10','d5'])
    args=p.parse_args()
    for label in args.labels:
        for mode in args.modes:probe(label,mode)
