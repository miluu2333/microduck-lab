"""Single-sample optical sensitivity of archived 7.40 V JPEG observations, no actuation."""
from __future__ import annotations
from pathlib import Path
import os,sys,ctypes,hashlib,json,math,itertools,csv,datetime,time,importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
if os.name=='nt':
    lib=ctypes.WinDLL('kernel32',use_last_error=True)
    lib.GetCurrentProcess.restype=ctypes.c_void_p
    cur=ctypes.c_void_p(lib.GetCurrentProcess())
    assert lib.SetPriorityClass(cur,0x40) and lib.GetPriorityClass(cur)==0x40
sys.dont_write_bytecode=True
HOME=Path(__file__).resolve().parent
ROOT=HOME.parent
VISION=ROOT/'vision_trial'
APP=Path('D:/资料/MicroDuck/15_双形态具身控制')
sys.path.insert(0,str(APP))
import duck_env,cv2,arena,numpy as np
cv2.setNumThreads(1)
FROZEN={'pixels.py':'6e2a25b5e17256830a20fd1ba6a528ddef8573e7cdf426e7cf543535bf0c4c6a',
        'odometry.py':'cb097f8d11d26d77d2173dc6f572afac117845c9e8a14faf631e001da73b91c0'}
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
for name,checksum in FROZEN.items():assert sha(VISION/name)==checksum
spec=importlib.util.spec_from_file_location('_private_optical_calibration',VISION/'pixels.py')
px=importlib.util.module_from_spec(spec)
spec.loader.exec_module(px)
SEEDS=(320773,606439,767197,884231)
def conditions():
    cases=[('base',0.,0.,0.,1.)]
    for cx in (-2.,-1.,-.5,-.25,-.125,.125,.25,.5,1.,2.):
        cases.append((f'cx{cx:+g}',cx,0.,0.,1.))
    for tilt in (-.2,-.1,-.05,.05,.1,.2):
        cases.append((f'tilt{tilt:+g}',0.,tilt,0.,1.))
    for mm in (-2.,-1.,-.5,.5,1.,2.):
        cases.append((f'height{mm:+g}',0.,0.,mm,1.))
    for gain in (.65,.75,.8,.85,.9,.95,1.05,1.10,1.15,1.2,1.25):
        cases.append((f'gain{gain:g}',0.,0.,0.,gain))
    for name,factor in [('all',1.),('half',.5),('quarter',.25)]:
        for i,(a,b,c) in enumerate(itertools.product([-1.,1.],repeat=3)):
            cases.append((name+str(i),.5*a*factor,.1*b*factor,c*factor,1.))
    return cases

def solve(rgb,prior,pan,tilt,first,condition):
    """No ground truth, trace, output pose, previous unbiased fit or score in this function."""
    _,cx,pitch,height,gain=condition
    px.CX=arena.CX+cx
    px.HEIGHT=arena.HEIGHT+.001*height
    if gain!=1.:rgb=cv2.LUT(rgb,np.clip(np.rint(np.arange(256)*gain),0,255).astype(np.uint8))
    try:
        pose,info=px.locate(rgb,pan,tilt+math.radians(pitch),prior,codec=True,tilt_prior=.0018)
    except px.FrameError as exc:return 'unsolved',None,None,str(exc)
    finally:
        px.CX=arena.CX
        px.HEIGHT=arena.HEIGHT
    if not np.isfinite(pose).all():return 'unsolved',None,None,'Nonfinite solution'
    innovation=math.hypot(pose[0]-prior[0],pose[1]-prior[1])
    if not first and (innovation>.022 or abs(px.wrap(pose[2]-prior[2]))>.08):
        return 'gate',pose,info,'Pose innovation outside capture range'
    return 'ok',pose,info,''

def grade(pose,truth,original,prior,first):
    x,y,yaw=truth
    a,b,p=pose
    def lateral(dx,dy):return float(arena.track_error(dx,dy))*1000
    obs=lateral(a,b)
    ref=lateral(x,y)
    old=lateral(*original[:2])
    alpha=1. if first else .60
    fx=prior[0]+alpha*(a-prior[0])
    fy=prior[1]+alpha*(b-prior[1])
    return dict(xy_mm=math.hypot(a-x,b-y)*1000,side_mm=obs-ref,heading_deg=math.degrees(px.wrap(p-yaw)),
        perturb_xy_mm=1000*math.hypot(a-original[0],b-original[1]),perturb_side_mm=obs-old,
        fused_xy_mm=1000*math.hypot(fx-x,fy-y),fused_side_mm=lateral(fx,fy)-ref)
def source(form,seed):
    folder,plan=('supply_trial','walkhip2') if form=='walk' else ('supply_roll','mean')
    return ROOT/folder/'holdout'/'740'/f'queue_{plan}_mix6_{seed}_fusion_jpeg_{form}'
def experiment(form,seed,cases):
    src=source(form,seed)
    p=src.with_suffix('.npz')
    m=load(src.with_suffix('.json'))
    done=load(src.with_suffix('.done.json'))
    assert done['vin']==7.40 and done['trace_sha256']==sha(p)
    assert m['options']==dict(alpha=.6,beta=1.30,gamma=.65,tilt_prior=.0018,codec=True)
    assert m['dropped']==0 and m['period']==20
    with np.load(p) as d:
        steps=d['frame_step']
        assert np.array_equal(steps,np.arange(0,m['samples']-1,20*90))
        assert list(d['vision_columns'])==['t','x','y','yaw','lane','seam','fit_rms','prior_x','prior_y','prior_yaw','pan','tilt']
        rgb=d['rgb']
        truth=d['trace'][steps]
        poses=d['vision'][steps//20]
        fused=d['input_frame'][steps]
        assert rgb.shape==(len(steps),240,320,3)
        assert np.array_equal(truth[:,0],poses[:,0])
    rows=[]
    for s,frame,known,xref,out in zip(steps,rgb,poses,truth,fused):
        t,_,_,_,_,_,_,p0,p1,p2,pan,tilt=known
        prior=(p0,p1,p2)
        first=bool(s==0)
        for condition in cases:
            code,cx,degh,mm,gain=condition
            status,pose,info,reason=solve(frame,prior,pan,tilt,first,condition)
            if code=='base':
                assert status=='ok' and np.allclose(pose,known[1:4],atol=1e-11,rtol=0)
                assert np.allclose(info,known[4:7],atol=1e-11,rtol=0)
                expected=np.array(pose[:2]) if first else np.array(prior[:2])+.60*(np.array(pose[:2])-np.array(prior[:2]))
                np.testing.assert_allclose(out[1:3],expected,atol=1e-11,rtol=0)
            row=dict(form=form,seed=seed,step=int(s),time_s=round(float(t),3),case=code,cx_px=cx,tilt_deg=degh,
                height_mm=mm,gain=gain,status=status,reason=reason)
            if pose is not None:
                row.update(x=pose[0],y=pose[1],yaw=pose[2],lane=int(info[0]),seams=int(info[1]),residual_mm=1000*info[2])
                row.update(grade(pose,(xref[1],xref[2],xref[7]),known[1:4],prior,first))
            rows.append(row)
    record=dict(form=form,seed=seed,path=p.relative_to(ROOT).as_posix(),sha256=done['trace_sha256'],
        sampled_frames=len(steps),available_frames=m['processed'],original_dynamic_peak_mm=m['max_mm'],
        original_dynamic_post_mm=m['transport']['peak_radius_5ms_mm'])
    return record,rows
def output(name,rows):
    with (HOME/name).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
def summarize(rows):
    valid=[r for r in rows if r['status']=='ok']
    data=dict(n=len(rows),accepted=len(valid),unsolved=sum(r['status']=='unsolved' for r in rows),
              rejected=sum(r['status']=='gate' for r in rows))
    for k in ('xy_mm','side_mm','heading_deg','fused_xy_mm','fused_side_mm','perturb_xy_mm','perturb_side_mm'):
        a=np.abs([r[k] for r in valid])
        data[k+'_max']=float(a.max()) if len(a) else None
        data[k+'_p95']=float(np.percentile(a,95)) if len(a) else None
        if k!='heading_deg':data[k+'_bad5']=int(np.sum(a>5.))
    return data
def main():
    start=time.perf_counter()
    cases=conditions()
    records=[]
    totals=[]
    for form in ('walk','roll'):
        data=[]
        for seed in SEEDS:
            r,rows=experiment(form,seed,cases)
            records.append(r)
            data.extend(rows)
            print(form,seed,r['sampled_frames'],'archived images',round(time.perf_counter()-start,1),'s',flush=True)
        output('observations_'+form+'.csv',data)
        for case in cases:
            code=case[0]
            subset=[r for r in data if r['case']==code]
            totals.append(dict(form=form,case=code,**summarize(subset)))
        for prefix in ('all','half','quarter'):
            totals.append(dict(form=form,case=prefix+'8corners',**summarize([r for r in data if r['case'].startswith(prefix)])))
        data.clear()
    output('summary.csv',totals)
    package=dict(cases=cases,archives=records,totals=totals,implementation_sha256=sha(Path(__file__)),
          env=dict(numpy=np.__version__,opencv=cv2.__version__,opencv_threads=cv2.getNumThreads(),python=sys.version),
          sources=FROZEN,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (HOME/'summary.json').write_text(json.dumps(package,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':main()
