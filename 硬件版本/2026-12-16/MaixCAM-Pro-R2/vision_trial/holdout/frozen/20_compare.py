"""A/B comparison on private copies of locomotion.py. All generated files stay here."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
APP = HERE.parents[1]
ROOT = APP.parent
sys.path.insert(0,str(APP))
sys.path.insert(1,str(HERE.parent))
import arena
from senses import line
from pivot import response
from locomotion import Locomotion, DT


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text(encoding='utf-8-sig'))


def data():
    report = read(HERE/'geometry.json')
    for rel, digest in report['source_sha256'].items():
        if fingerprint(ROOT/rel) != digest:
            raise ValueError(f'Geometry source changed; run extract.py first: {rel}')
    return report


def parse_weights(report, file=None):
    weights = {k:v['baseline_g'] for k,v in report['pairs'].items()}
    if file is None:
        return weights
    supplied = read(file)
    if not isinstance(supplied,dict) or set(supplied) != set(weights):
        raise ValueError('Weigh the three isolated components in grams. See weights_template.json.')
    for k,grams in supplied.items():
        if type(grams) not in (float,int) or not math.isfinite(grams) or grams <= 0:
            raise ValueError(f'Need a positive measured mass in grams for {k}')
    return supplied


def shift(mass,p):
    return mass*(np.dot(p,p)*np.eye(3)-np.outer(p,p))


def box_inertia(mass,dims):
    return mass*np.diag((dims@dims)-dims**2)/12


def inertia(body):
    r = np.empty(9)
    mj.mju_quat2Mat(r,body.iquat)
    r = r.reshape(3,3)
    return r @ np.diag(body.inertia) @ r.T, r


def refit(spec,report,weights,use_new=True):
    # The old CAD origin is the walk housing datum. Roller STAND lifts
    # the whole assembly 18.5 mm, not the mounting relative to trunk_base.
    m = spec.compile()
    old = m.body('trunk_base')
    origin = np.array(report['old_frame'])*.001
    np.testing.assert_allclose(old.pos,origin,atol=1e-8)
    np.testing.assert_allclose(old.quat,[1.,0.,0.,0.],atol=1e-8)
    mass = old.mass.item()
    center = old.ipos.copy()
    tensor, axes = inertia(old)
    origin_inertia = tensor + shift(mass,center)
    first = mass*center
    for name,pair in report['pairs'].items():
        for variant, grams in [('old',-pair['baseline_g']),('new' if use_new else 'old',weights[name])]:
            p = .001*np.array(pair[variant]['center_mm']) - origin
            dims = .001*np.array(pair[variant]['size_mm'])
            dm = grams/1000
            mass += dm
            first += dm*p
            origin_inertia += box_inertia(dm,dims) + shift(dm,p)
        for suffix in ('','_collision'):
            g = spec.geom('maix_'+name+suffix)
            np.testing.assert_allclose(g.pos+origin,.001*np.array(pair['old']['center_mm']),atol=1e-7)
            np.testing.assert_allclose(2*g.size,.001*np.array(pair['old']['size_mm']),atol=2e-7)
            g.pos = p
            g.size = dims*.5
    if mass <= 0:
        raise ValueError('Invalid fitted body mass')
    center = first/mass
    tensor = origin_inertia - shift(mass,center)
    values, vectors = np.linalg.eigh(tensor)
    if values[0] <= 0 or values[2] >= values[0]+values[1]:
        raise ValueError('Principal moments are not physically consistent')
    # Preserve axis ordering and signs of the original principal frame.
    values = values[::-1].copy()
    vectors = vectors[:,::-1].copy()
    vectors[:,np.diag(axes.T@vectors)<0] *= -1
    if np.linalg.det(vectors) < 0:
        vectors[:,2] *= -1
    q = np.empty(4)
    mj.mju_mat2Quat(q,vectors.ravel())
    trunk = spec.body('trunk_base')
    trunk.mass = mass
    trunk.ipos = center
    trunk.fullinertia = [np.nan,0.,0.,0.,0.,0.]
    trunk.inertia = values
    trunk.iquat = q
    verify = spec.compile()
    actual = verify.body('trunk_base')
    np.testing.assert_allclose(inertia(actual)[0],tensor,rtol=1e-10,atol=1e-13)
    np.testing.assert_allclose(actual.ipos,center,atol=1e-12)
    return spec


def private_adapter(report,weights,use_new=True):
    module = importlib.util.spec_from_file_location('_private_fit',APP/'locomotion.py')
    copy = importlib.util.module_from_spec(module)
    module.loader.exec_module(copy)
    factory = copy._scene
    copy._scene = lambda form: refit(factory(form), report, weights, use_new)
    return copy.Locomotion


def static(bot):
    bot.reset()
    m,d = bot.m,bot.d
    trunk = m.body('trunk_base')
    return dict(total_g=float(m.body_mass.sum()*1000),trunk_g=float(trunk.mass.item()*1000),
                com_mm=(d.subtree_com[bot.base]*1000).tolist(),trunk_local_mm=(trunk.ipos*1000).tolist(),
                principal_kg_m2=trunk.inertia.tolist(),
                start_pose=d.qpos[:7].tolist(),nactuators=m.nu)


def compare_com(old,new,report,weights,geometry_only=True):
    # Cross-check the solver's whole-body COM using independent first moments.
    old_sum = np.array(old['com_mm'])*old['total_g']
    offset = np.array(old['start_pose'][:3])*1e3-np.array(report['old_frame'])
    delta_mass = 0.
    for k,p in report['pairs'].items():
        old_sum -= p['baseline_g']*(offset+np.array(p['old']['center_mm']))
        old_sum += weights[k]*(offset+np.array(p['new']['center_mm']))
        delta_mass += weights[k]-p['baseline_g']
    np.testing.assert_allclose(new['total_g'],old['total_g']+delta_mass,atol=1e-8)
    np.testing.assert_allclose(new['com_mm'],old_sum/new['total_g'],atol=1e-8,rtol=0)
    if geometry_only:
        assert abs(new['total_g']-old['total_g']) < 1e-8
    return dict(com_delta_mm=(np.array(new['com_mm'])-old['com_mm']).tolist(),
                trunk_delta_mm=(np.array(new['trunk_local_mm'])-old['trunk_local_mm']).tolist(),
                inertia_pct=((np.array(new['principal_kg_m2'])/old['principal_kg_m2']-1)*100).tolist())


def lap(bot, label):
    bot.reset()
    raw=[]
    winding=last=0.
    loss=0
    status='timeout'
    for i in range(65*50):
        if i%5 == 0:
            s=bot.state()
            pan,tilt=s['pan'],s['tilt']
            img=arena.camera(s['x'],s['y'],s['yaw'],pan,tilt)
            cmd=line(img,pan,tilt,bot.form)
            loss = 0 if cmd['ok'] else loss+1
            err=arena.track_error(s['x'],s['y'])
            raw.append([i*DT,s['x'],s['y'],s['yaw'],s['vx'],pan,tilt,cmd['vx'],cmd['wz'],err])
            if loss>5 or abs(err)>.36:
                status='lost'
                break
            if winding>5.8 and s['x']>=0. and s['y']<.25:
                status='lap'
                break
        s=bot.step(cmd['vx'],0.,cmd['wz'],0.,-.24)
        if s['fallen'] or s['contact']:
            status='fell' if s['fallen'] else 'clearance'
            break
        diff=s['yaw']-last
        winding+=math.atan2(math.sin(diff),math.cos(diff))
        last=s['yaw']
    r=np.array(raw)
    np.savetxt(HERE/f'{label}_{bot.form}.csv',r,delimiter=',',fmt='%.7f',comments='',
               header='t,x,y,yaw,vx,pan,tilt,v_ref,w_ref,error_m')
    return dict(outcome=status,t_s=round(i*DT,2),heading_rad=round(winding,4),
                max_mm=round(float(np.max(abs(r[:,-1])))*1000,2),
                rms_mm=round(float(np.mean(r[:,-1]**2)**.5)*1000,2))


def run(args):
    report=data()
    weights=parse_weights(report,args.weights)
    new_adapter=private_adapter(report,weights)
    destination='weighed' if args.weights else 'equal'
    trials={}
    hashes={p:fingerprint(APP/p) for p in ('locomotion.py','senses.py','arena.py')}
    for f in ('walk','roll'):
        old=Locomotion(f)
        new=new_adapter(f)
        before,after=static(old),static(new)
        result=trials[f]=dict(old=before,new=after,delta=compare_com(before,after,report,weights,not args.weights))
        print(f, result['delta'], flush=True)
        for k,b in [('old',old),('new',new)]:
            if not args.static:
                result[k]['turn']=[response(b,w) for w in (.55,-.55,.30,-.30)]
                result[k]['line']=lap(b,'reference' if k=='old' else destination)
                print(f,k,result[k]['line'],flush=True)
            b.close()
    if args.static:
        return
    assert all(h==fingerprint(APP/p) for p,h in hashes.items())
    summary=dict(mode=destination,weights_g=weights,sha256=hashes,mujoco=mj.__version__,trials=trials)
    (HERE/f'{destination}.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    with (HERE/f'{destination}_turns.csv').open('w',encoding='utf8',newline='') as file:
        sink=csv.DictWriter(file,fieldnames=['case',*trials['walk']['old']['turn'][0].keys()])
        sink.writeheader()
        for pair in trials.values():
            for k in ('old','new'):
                for row in pair[k]['turn']:
                    sink.writerow(dict(case=k,**row))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--static',action='store_true')
    run(parser.parse_args())
