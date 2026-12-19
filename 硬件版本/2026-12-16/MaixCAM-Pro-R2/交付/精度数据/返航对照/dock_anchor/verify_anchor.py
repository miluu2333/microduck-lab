"""Independent CSV recomputation. Does not import the controller, sensor or estimator."""
import sys
sys.dont_write_bytecode=True
from paths import configure, HERE, LOCAL, PREC, precision_env
import csv, math, hashlib, json, random

OUT=HERE/'runs'
FORMS=('walk','roll')
CASES=('tracked','uncorrected','occluded')

def check(valid,what):
    if not valid:
        raise ValueError(what)

def near(x,y,epsilon=1e-8):
    check(abs(x-y)<epsilon,f'{x} and {y} differ')

def read(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(form,case):
    name=form+'_'+case
    meta=OUT/(name+'.json')
    data=json.loads(meta.read_bytes())
    cfg=data['configuration']
    check(data['key']==name and cfg['case']==case and cfg['form']==form,'condition mismatch')
    expected=[HERE,LOCAL,PREC,precision_env.APP,precision_env.APP/'physics/ft_fit']
    for file,sha in data['source_sha256'].items():
        check(any((p/file).is_file() and digest(p/file)==sha for p in expected),f'source changed: {file}')
    check(cfg['offset_mm']==[8.,0.] and cfg['common_drift_mm_s']==[.10,-.08],'specified drift')
    check(cfg['interval_ms']==50 and cfg['delay_ms']==60 and cfg['body_sigma_mm']==.35
          and cfg['anchor_sigma_mm']==.50,'clock or uncertainty')
    check(cfg['body_seed']==67173+int(form=='roll') and cfg['anchor_seed']==83057+int(form=='roll'),'RNG seeds')
    check(data['cpu']>=0 and data['thread_limit']==1 and data['priority']=='IDLE_PRIORITY_CLASS','single CPU')
    check(data['prefix']['prefix_valid'] and data['prefix']['prefix_max_abs_diff']<1e-8,'input checkpoints')
    files=[OUT/(name+'_'+k+'.csv') for k in ('anchor','fixes','control','physics')]
    packets,fixes,control,frames=[read(p) for p in files]
    ending=data['controller']
    result=data['assessment']
    lost=ending['rejected_fix']
    check(len(fixes)==len(control)+101+int(lost)==data['samples'],'misaligned observations')
    check(len(frames)==4*(len(control)+int(lost))+1==result['physical_frames'],'misaligned physics')
    handoff=float(frames[0]['time_s'])
    if case=='occluded':
        near(data['occlusion_start_s'],handoff+.8)
    else:
        check(data['occlusion_start_s'] is None,'unexpected outage')
    anchor_rng=random.Random(cfg['anchor_seed'])
    body_rng=random.Random(cfg['body_seed'])
    def coordinate(x,t,axis,rng,sigma):
        offset=cfg['offset_mm'][axis]
        drift=cfg['common_drift_mm_s'][axis]*max(t,0.)
        return x+.001*(offset+drift+rng.gauss(0.,sigma))
    for i,p in enumerate(packets):
        s,arrival=float(p['capture_s']),float(p['due_s'])
        near(s,(cfg['first_capture_ms']+i*50)/1000.)
        near(arrival,s+.06)
        check(i==int(p['seq']),'sequence')
        missing=case=='occluded' and s>=handoff+.8-1e-8
        check(bool(int(p['received']))!=missing,'loss injection')
        for dim,axis in enumerate(('x_m','y_m')):
            if missing:
                check(p[axis]=='','synthetic value for lost packet')
            else:
                near(float(p[axis]),coordinate(cfg['marker_world_m'][dim],s,dim,anchor_rng,.5))
    x0,y0=data['model']['reference_xy_m']
    valid=[]
    observed=[]
    cursor=0
    delays=[]
    effective=[]
    for j,f in enumerate(fixes):
        if j<100:
            t,x,y=(j-100)*.02,x0,y0
        else:
            base=frames[(j-100)*4]
            t,x,y=(float(base[k]) for k in ('time_s','x_m','y_m'))
            near(float(f['yaw_rad']),math.radians(round(math.degrees(float(base['yaw_rad']))*10)/10))
            near(float(f['forward_m_s']),round(float(base['forward_mm_s'])*10)/10000.)
        near(float(f['time_s']),t)
        raw=[coordinate(x,t,0,body_rng,.35),coordinate(y,t,1,body_rng,.35)]
        near(raw[0],float(f['raw_x_m']))
        near(raw[1],float(f['raw_y_m']))
        while cursor<len(packets) and float(packets[cursor]['due_s'])<=t+1e-8:
            p=packets[cursor]
            if int(p['received']):
                valid.append(p)
            cursor+=1
        check(len(valid)>=8 and int(f['latest_id'])==int(valid[-1]['seq']),'wrong packet or future lookahead')
        window=valid[-8:]
        ages=[1000*(t-float(p['capture_s'])) for p in window]
        near(ages[-1],float(f['age_ms']))
        check(ages[-1]>=60-1e-5,'future measurement')
        use=case!='uncorrected'
        check(use==bool(int(f['used'])),'wrong reference mode')
        if use and ages[-1]>140+1e-5:
            check(j==len(fixes)-1 and f['status']=='anchor_timeout' and lost and
                  f['x_m']=='' and f['y_m']=='','stale data accepted')
            break
        if use:
            check(ages[0]<=500+1e-5,'invalid averaging window')
            delays.append(ages[-1])
            effective.append(sum(ages)/8)
        xy=[]
        for axis,col in enumerate(('x_m','y_m')):
            value=raw[axis]-(math.fsum(float(p[col]) for p in window)/8 if use else 0.)
            near(value,float(f[col]))
            xy.append(value)
        observed.append(xy)
        check(f['status']=='ok','missing valid observation')
    check(cursor==len(packets),'trailing unavailable packets')
    center=[math.fsum(z[d] for z in observed[:100])/100 for d in (0,1)]
    near(center[0],data['home']['x'])
    near(center[1],data['home']['y'])
    m=[1000*math.dist(center,z) for z in observed[100:]]
    for i,row in enumerate(control):
        near(float(row['time_s']),float(fixes[i+101]['time_s']))
        near(float(row['measured_error_mm']),m[i+1])
        near(float(row['x_observed_m']),observed[i+101][0])
        near(float(row['y_observed_m']),observed[i+101][1])
    truth=[]
    unsafe=0
    for i,r in enumerate(frames):
        near(float(r['time_s']),handoff+.005*i)
        check(int(r['index'])==i,'bad physical sequence')
        err=1000*math.hypot(float(r['x_m'])-x0,float(r['y_m'])-y0)
        near(err,float(r['err_mm']))
        truth.append(err)
        unsafe+=any(int(r[k]) for k in ('fallen','virtual_contact','warning'))
    check(unsafe==result['terminal_unsafe_frames'],'warning count')
    complete=not lost and ending['zero_ticks']==200 and len(control)>=200 and all(
             row['phase']=='validate' for row in control[-200:])
    check(complete==result['window_complete'],'verification window')
    if complete:
        check(sum(int(row['window']) for row in frames)==801,'wrong window')
        for i,r in enumerate(frames[-801:]):
            near(float(r['relative_s']),.005*(i-400))
        near(max(m[-201:]),ending['max_mm'])
        near(truth[-401],result['stop_mm'])
        near(truth[-1],result['plus2_mm'])
        near(max(truth[-801:]),result['max_mm'])
        count=sum(v>5 for v in truth[-801:])
        check(count==result['over_limit'],'outliers')
        measured=max(m[-201:])<=5 and abs(float(control[-1]['forward_mm_s']))<5 and unsafe==0
        passed=count==0 and abs(float(frames[-1]['forward_mm_s']))<5 and unsafe==0
        check(ending['accepted']==measured and result['truth_pass']==passed and
              result['demonstrated']==(measured and passed),'independent verdict mismatch')
    else:
        check(not ending['accepted'] and not result['truth_pass'] and not result['demonstrated'],'incomplete trial accepted')
        check(sum(int(row['window']) for row in frames)==0,'artificial review window')
    if case=='occluded':
        check(lost and ending['reason']=='anchor_timeout' and not complete,'timeout not rejected')
    return dict(name=name,form=form,case=case,body_seed=cfg['body_seed'],anchor_seed=cfg['anchor_seed'],
        pulses=len(ending['plans']),controller_accept=ending['accepted'],reason=ending['reason'],
        measured_peak_mm=ending['max_mm'],truth_stop_mm=result.get('stop_mm'),
        truth_plus2_mm=result.get('plus2_mm'),truth_peak_mm=result.get('max_mm'),
        truth_max_speed_mm_s=result.get('max_speed_mm_s'),truth_over_5mm=result.get('over_limit'),
        samples_5ms=result.get('window_samples',0),completion=complete,truth_pass=result['truth_pass'] if complete else None,
        demonstrated=result['demonstrated'],earliest_delay_ms=round(min(delays),6) if delays else None,
        latest_delay_ms=round(max(delays),6) if delays else None,
        effective_min_ms=round(min(effective),6) if effective else None,
        effective_max_ms=round(max(effective),6) if effective else None,
        rejected_age_ms=round(float(fixes[-1]['age_ms']),6) if lost else None,
        reject_after_loss_ms=round(1000*(float(fixes[-1]['time_s'])-data['occlusion_start_s']),6) if lost else None,
        sha256={f.name:digest(f) for f in [meta,*files]})

def main():
    configure()
    items=[]
    for form in FORMS:
        for case in CASES:
            r=verify(form,case)
            items.append(r)
            print(r['name'],r['reason'],'peak',r['truth_peak_mm'],'measured',r['measured_peak_mm'],
                  'samples',r['samples_5ms'],'lost age',r['rejected_age_ms'])
        a=read(OUT/(form+'_tracked_physics.csv'))
        b=read(OUT/(form+'_occluded_physics.csv'))
        check(len(a)>len(b),'occlusion prefix too long')
        for x,y in zip(a,b):
            check(all(x[k]==y[k] for k in ('x_m','y_m','yaw_rad','time_s')),'pre-loss trajectory changed')
    with (HERE/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=[k for k in items[0] if k!='sha256'],extrasaction='ignore')
        w.writeheader()
        w.writerows(items)
    (HERE/'summary.json').write_text(json.dumps(items,indent=2,allow_nan=False),encoding='utf8')

if __name__=='__main__':
    main()

