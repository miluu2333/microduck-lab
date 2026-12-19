"""Audit saved Pilot/FT command sequences and FineReturn pulses. No controller search or pose reset."""
import sys, os, ctypes, hashlib, csv, math, json, platform
from pathlib import Path
sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'

def pin_cpu():
    if os.name == 'nt':
        api = ctypes.WinDLL('kernel32',use_last_error=True)
        handle = ctypes.c_void_p(-1)
        mask, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not api.GetProcessAffinityMask(handle, ctypes.byref(mask), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        bit = mask.value & -mask.value
        if not api.SetProcessAffinityMask(handle, ctypes.c_size_t(bit)):
            raise ctypes.WinError(ctypes.get_last_error())
        return bit.bit_length()-1
    if hasattr(os, 'sched_getaffinity'):
        core = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {core})
        return core
    raise RuntimeError('Requires CPU affinity support')

DIR = Path(__file__).resolve().parent
PREC = DIR.parent/'precision'
sys.path.insert(0, str(PREC))
if __name__ == '__main__':
    cpu = pin_cpu()
import precision_env
from plant import make_plant
from fine_return import Pulse, advance
import mujoco as mj
import numpy as np
import onnxruntime as ort

def check(cond, msg):
    if not cond:
        raise ValueError(msg)

def near(a,b,tag,eps=1.e-8):
    check(abs(a-b) <= eps, f'{tag}: {a} vs {b}')
    return abs(a-b)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit(form, engine='ft', variant=''):
    key=engine+'_'+form
    src=PREC/(key+'_input.json')
    key+=variant
    meta=PREC/(key+'.json')
    ref=PREC/(key+'.csv')
    rec=json.loads(src.read_bytes())
    log=json.loads(meta.read_bytes())
    with ref.open('r', encoding='utf-8-sig', newline='') as f:
        rows=list(csv.DictReader(f))
    check(rec['engine']==engine and rec['form']==form and log['key']==key,'mismatched source')
    check(log['input_sha256']==digest(src),'input hash')
    check([s[0] for s in rec['states']]==['lap','pivot','approach','inspect','return','settle','idle'],'missing phase')
    plans=[Pulse(**plan['pulse']) for plan in log['plans']]
    check(len(rows)==1+log['ticks']==201+sum(p.n+p.rest for p in plans),'unexpected pulse timing')
    check(all(r['phase']=='validate' for r in rows[-200:]),'not final 4s')
    b=make_plant(engine,form)
    try:
        h=float(b.m.opt.timestep)
        near(h,.005,'MuJoCo step',1.e-14)
        x0,y0=map(float,b.d.qpos[:2])
        check((x0,y0)==(0.,0.),'STAND must match the original fixed world origin')
        errors={'input':0.,'time_s':0.,'x_m':0.,'y_m':0.,'yaw_rad':0.,'vx_m_s':0.,'base_height_m':0.,'err_mm':0.}
        def compare(k,a,v):
            errors[k]=max(errors[k], near(a,v,k))
        def healthy(s):
            check(not s['fallen'] and not s['contact'],f"unsafe at {s['t']}")
        def control(s,j):
            healthy(s)
            r=rows[j]
            check(r['fallen']=='False', 'old run failed')
            for col,k in [('time_s','t'),('x_m','x'),('y_m','y'),('yaw_rad','yaw'),('vx_m_s','vx'),('base_height_m','height')]:
                compare(col, s[k],float(r[col]))
            compare('err_mm',math.hypot(s['x']-x0,s['y']-y0)*1000,float(r['err_mm']))
        stage={round(t/.02):(name,t,x,y,yaw) for name,t,x,y,yaw in rec['states']}
        ticks=0
        seen=[]
        for cmd in rec['commands']:
            if not cmd:
                b.hold()
                continue
            s=b.step(*cmd)
            ticks+=1
            healthy(s)
            if ticks in stage:
                name,*values=stage[ticks]
                seen.append(name)
                for f,v in zip(('t','x','y','yaw'),values):
                    compare('input',s[f],v)
        check(len(seen)==7 and ticks==log['input_ticks'], 'missing stage or control tick')
        for k in ('t','x','y','yaw'):
            compare('input',b.state()[k],rec['end'][k])
        control(b.state(),0)
        j=0
        for plan in plans:
            for i in range(plan.n+plan.rest):
                j+=1
                check(rows[j]['phase']=='search','unexpected correction phase')
                control(advance(b,plan,i),j)
        start=float(b.d.time)
        scratch=mj.MjData(b.m)
        data=[]
        def capture():
            # Read the integrated free joint. Rebuild base orientation only on a scratch data object.
            m,d=b.m,b.d
            i=len(data)
            near(float(d.time), start+i*h,'5ms clock',1.e-9)
            scratch.qpos[:]=d.qpos
            mj.mj_kinematics(m,scratch)
            rot=scratch.xmat[b.base]
            yaw=math.atan2(rot[3],rot[0])
            x,y,z=map(float,d.qpos[:3])
            vx,vy=map(float,d.qvel[:2])
            row=dict(step=i,time_s=float(d.time),relative_s=(i-400)*h,logged_20ms=int(i%4==0),
                x_m=x,y_m=y,yaw_rad=yaw,base_height_m=z,err_mm=1000*math.hypot(x-x0,y-y0),
                world_vx_mm_s=1000*vx,world_vy_mm_s=1000*vy,xy_speed_mm_s=1000*math.hypot(vx,vy),
                forward_mm_s=1000*(vx*math.cos(yaw)+vy*math.sin(yaw)),base_up=float(rot[8]),
                fallen=int(z<.075 or rot[8]<.5),virtual_contact=int(b._clearance(x,y)<(.20 if form=='roll' else .16)),
                warning=int(any(d.warning.number)))
            data.append(row)
            check(all(math.isfinite(v) for v in row.values()), 'nonfinite physics state')
        class Observer:
            def __getattr__(self,key):
                return getattr(mj,key)
            def mj_step(self,model,d):
                check(model is b.m and d is b.d,'unexpected physics instance')
                mj.mj_step(model,d)
                capture()
        # Replace only the module reference of this in-memory adapter, not the source or mujoco library.
        scope=b.step.__func__.__globals__
        previous=scope['mj']
        check(previous is mj,'unexpected MuJoCo adapter')
        capture()
        scope['mj']=Observer()
        try:
            for _ in range(200):
                j+=1
                control(b.step(0.,0.,0.),j)
        finally:
            scope['mj']=previous
        check(len(data)==801 and j==len(rows)-1,'wrong sample count')
        for a,r in zip(data[::4],rows[-201:]):
            for k in ('time_s','x_m','y_m','yaw_rad','base_height_m','err_mm'):
                compare(k,a[k],float(r[k]))
            compare('vx_m_s',a['forward_mm_s']/1000,float(r['vx_m_s']))
        stop=data[400]
        last=data[-1]
        for s in data:
            s['from_stop_mm']=1000*math.hypot(s['x_m']-stop['x_m'],s['y_m']-stop['y_m'])
        near(stop['err_mm'],log['stop_mm'],'stop')
        near(last['err_mm'],log['plus2_mm'],'end')
        near(last['from_stop_mm'],log['drift_mm'],'drift')
        def report(chunk):
            peak=max(chunk,key=lambda r:r['err_mm'])
            return dict(n=len(chunk),max_mm=peak['err_mm'],peak_relative_s=peak['relative_s'],
                above_5mm=sum(r['err_mm']>5 for r in chunk),
                max_xy_speed_mm_s=max(r['xy_speed_mm_s'] for r in chunk),
                xy_speed_ge_5mm_s=sum(r['xy_speed_mm_s']>=5 for r in chunk),
                unsafe_steps=sum(bool(r['warning'] or r['fallen'] or r['virtual_contact']) for r in chunk))
        result=dict(key=key,options=log['options'],inputs={p.name:digest(p) for p in (src,meta,ref)},
            stages=seen,world_origin_m=[x0,y0],commands=ticks,holds=len(rec['commands'])-ticks,
            return_start_s=rec['states'][4][1],idle_s=rec['end']['t'],idle_mm=float(rows[0]['err_mm']),
            pulse_count=len(plans),pulse_control_ticks=j-200,checked_control_rows=len(rows),
            control_max_abs_diff=errors,dt_s=h,stop_s=stop['time_s'],stop_mm=stop['err_mm'],
            stop_yaw_rad=stop['yaw_rad'],plus2_yaw_rad=last['yaw_rad'],plus2_mm=last['err_mm'],drift_mm=last['from_stop_mm'],
            max_drift_after_mm=max(r['from_stop_mm'] for r in data[400:]),end_forward_mm_s=last['forward_mm_s'],
            end_xy_speed_mm_s=last['xy_speed_mm_s'],before=report(data[:401]),after=report(data[400:]),
            total=report(data),old_20ms=report(data[::4]))
        result['pass_5ms_position']=result['total']['above_5mm']==0 and result['total']['unsafe_steps']==0
        result['original_rule']=result['old_20ms']['max_mm']<=5. and abs(result['end_forward_mm_s'])<5.
        check(result['original_rule']==log['success'],'old verdict mismatch')
        with (DIR/(key+'_5ms.csv')).open('w', encoding='utf8', newline='') as out:
            wr=csv.DictWriter(out,fieldnames=list(data[0]))
            wr.writeheader()
            wr.writerows(data)
        return result
    finally:
        b.close()

if __name__=='__main__':
    base=precision_env.APP
    files=[PREC/k for k in ('record.py','evaluate.py','fine_return.py','precision_env.py')]+[
        base/k for k in ('locomotion.py','pilot.py','plant.py','mapping.py','physics/ft_fit/compare.py')]
    summary=dict(cpu=cpu,python=platform.python_version(),mujoco=mj.__version__,onnxruntime=ort.__version__,
                 numpy=np.__version__,code_sha256={f.name:digest(f) for f in files+[Path(__file__)]},runs=[])
    for form in ('walk','roll'):
        result=audit(form)
        print(result['key'],result['total'],result['control_max_abs_diff'],flush=True)
        summary['runs'].append(result)
    (DIR/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')

