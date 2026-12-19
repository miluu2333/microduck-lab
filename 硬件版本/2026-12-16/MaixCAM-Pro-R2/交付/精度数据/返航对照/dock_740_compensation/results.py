"""Independent position and scoring audit of all recorded controller observations."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dock_740'))
from setup740 import configure
import csv,json,math,random,hashlib
ROOT=HERE/'runs'
SEED={'first':(67173,83057),'noiseA':(73211,95411),'noiseB':(73217,95417)}
def check(test,key):
    if not test:
        raise ValueError(key)
def near(a,b,tol=1e-8):
    check(abs(a-b)<tol,f'{a} vs {b}')
def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))
def sha(f):
    with f.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def verify(mode,label,form):
    path=ROOT/mode/label
    first=ROOT/mode/'first'
    source=path/(form+'.json')
    data=json.loads(source.read_bytes())
    cfg=data['configuration']
    prefix=data['prefix']
    audit=json.loads((first/f'{form}_verified.json').read_bytes())
    check(data['mode']==mode and data['trial']==label and data['key']==form,'case metadata')
    near(data['model']['kp'],30/7.4 if mode=='ratio' else 4.)
    near(data['model']['vin_v'],7.4)
    near(data['model']['supply_drop_ohm'],.1)
    near(data['model']['dt_s'],.005)
    check(prefix['model']==data['model']==audit['model'],'model metadata')
    if label=='first':
        for field in ('input_sha256','compensation_input_sha256'):
            check(all(sha(Path(k))==v for k,v in data[field].items()),'source hashes')
        check(audit['prefix_max_diff']<1e-8,'original replay')
    else:
        check(data['original_740_input_sha256']==sha(first/f'{form}_commands.json'),'prefix source')
        check(data['replay_source_sha256']==sha(HERE/'repeat.py'),'repeat source')
        check(data['prefix_max_abs_diff']<1e-8,'prefix mismatch')
    offset=(1 if label=='first' else 2)*int(form=='roll')
    check((cfg['body_seed'],cfg['anchor_seed'])==tuple(n+offset for n in SEED[label]),'RNG')
    check(cfg['offset_mm']==[8.,0.] and cfg['common_drift_mm_s']==[.1,-.08],'drift config')
    check((cfg['body_sigma_mm'],cfg['anchor_sigma_mm'],cfg['delay_ms'],cfg['interval_ms'])==(.35,.5,60,50),'noise and timing')
    row=dict(mode=mode,trial=label,form=form,live_pilot=label=='first',
        kp=data['model']['kp'],body_seed=cfg['body_seed'],anchor_seed=cfg['anchor_seed'],
        pilot=prefix['reason'],pilot_completed=prefix['prefix_valid'],nav_calls=prefix['planner_calls'],
        lap_finished=audit['original_pilot_lap']['completed'],lap_peak_mm=audit['original_pilot_lap']['peak_mm'],
        lap_over_5=audit['original_pilot_lap']['over_5mm'],lap_samples=audit['original_pilot_lap']['samples'],
        entry_mm=None,measured_peak_mm=None,controller_accepted=None,physical_stop_mm=None,
        physical_plus2_mm=None,physical_peak_mm=None,over_5_count=None,window_samples=None,
        max_speed_mm_s=None,demonstrated=False,message=prefix['reason'],source=str(source.relative_to(HERE)),sha256=sha(source))
    if not prefix['prefix_valid']:
        check('controller' not in data,'failed mission should not enter terminal')
        return row
    check(prefix['planner_calls']>0 and prefix['laps']==1 and prefix['backend']=='local_skills+SmolVLM+mini_vla','Pilot integration')
    if label=='first':
        check(audit['terminal_max_diff']<1e-8,'motion mismatch')
    packets,poses,control,physical=[read(path/f'{form}_{item}.csv') for item in ('anchor','fixes','control','physics')]
    bgen=random.Random(cfg['body_seed'])
    agen=random.Random(cfg['anchor_seed'])
    def observed(rng,t,x,y,sig):
        return x+(8.+.1*max(t,0.)+rng.gauss(0.,sig))/1000., y+(-.08*max(t,0.)+rng.gauss(0.,sig))/1000.
    for i,r in enumerate(packets):
        t=-3.+.05*i
        x,y=observed(agen,t,.32,-.042,.5)
        near(float(r['capture_s']),t)
        near(float(r['due_s']),t+.060)
        near(float(r['x_m']),x)
        near(float(r['y_m']),y)
        check(int(r['received'])==1 and int(r['seq'])==i,'anchor missing')
    check(len(poses)==101+len(control) and len(physical)==1+4*len(control),'sample count')
    loc=[]
    head=0
    for i,f in enumerate(poses):
        if i<100:
            t=(i-100)*.02
            x,y=data['model']['reference_xy_m']
        else:
            phys=physical[4*(i-100)]
            t,x,y=(float(phys[k]) for k in ('time_s','x_m','y_m'))
        near(float(f['time_s']),t)
        measured=observed(bgen,t,x,y,.35)
        near(float(f['raw_x_m']),measured[0])
        near(float(f['raw_y_m']),measured[1])
        while head<len(packets) and float(packets[head]['due_s'])<=t+1e-8:
            head+=1
        check(int(f['latest_id'])==head-1 and head>=8,'future reference')
        recent=packets[head-8:head]
        check(.05999999<=t-float(recent[-1]['capture_s'])<=.10000001,'latency mismatch')
        point=tuple(v-math.fsum(float(p[col]) for p in recent)/8 for v,col in zip(measured,('x_m','y_m')))
        near(float(f['x_m']),point[0])
        near(float(f['y_m']),point[1])
        loc.append(point)
    home=tuple(math.fsum(z[k] for z in loc[:100])/100. for k in (0,1))
    near(home[0],data['home']['x'])
    near(home[1],data['home']['y'])
    errors=[1000*math.dist(home,p) for p in loc[100:]]
    for i,c in enumerate(control,1):
        near(float(c['measured_error_mm']),errors[i])
        near(float(c['time_s']),float(poses[i+100]['time_s']))
        near(float(c['x_observed_m']),loc[i+100][0])
        near(float(c['y_observed_m']),loc[i+100][1])
    ref=data['model']['reference_xy_m']
    truth=[]
    unsafe=0
    for i,p in enumerate(physical):
        near(float(p['time_s']),float(physical[0]['time_s'])+i*.005)
        val=1000*math.hypot(float(p['x_m'])-ref[0],float(p['y_m'])-ref[1])
        near(float(p['err_mm']),val)
        truth.append(val)
        unsafe+=any(int(p[k]) for k in ('fallen','virtual_contact','warning'))
    a=data['assessment']
    ctl=data['controller']
    row.update(entry_mm=truth[0],controller_accepted=ctl['accepted'],message=ctl['reason'])
    if a['window_complete']:
        check(ctl['zero_ticks']==200 and all(c['phase']=='validate' for c in control[-200:]),'interrupted')
        check(len(truth)>=801 and sum(int(p['window']) for p in physical)==801,'window count')
        for j,p in enumerate(physical[-801:]):
            near(float(p['relative_s']),.005*(j-400))
        peak=max(truth[-801:])
        over=sum(v>5 for v in truth[-801:])
        obs=max(errors[-201:])
        near(obs,ctl['max_mm'])
        near(peak,a['max_mm'])
        near(truth[-401],a['stop_mm'])
        near(truth[-1],a['plus2_mm'])
        check(over==a['over_limit'],'outliers')
        accepted=obs<=5 and abs(float(control[-1]['forward_mm_s']))<5
        passed=not unsafe and over==0 and abs(float(physical[-1]['forward_mm_s']))<5.
        check(accepted==ctl['accepted'] and (passed and accepted)==a['demonstrated'],'verdict')
        row.update(measured_peak_mm=obs,physical_stop_mm=truth[-401],physical_plus2_mm=truth[-1],physical_peak_mm=peak,
                   over_5_count=over,window_samples=801,max_speed_mm_s=max(float(p['speed_mm_s']) for p in physical[-801:]),
                   demonstrated=passed and accepted)
    else:
        check(not a['demonstrated'] and not ctl['accepted'],'incomplete accepted')
    return row

def main():
    configure()
    rows=[]
    for mode,labels in (('ratio',('first','noiseA','noiseB')),('kp400',('first',))):
        for label in labels:
            for form in ('walk','roll'):
                row=verify(mode,label,form)
                rows.append(row)
                print(mode,label,form,row['message'],row['physical_peak_mm'],row['demonstrated'])
    with (HERE/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (HERE/'summary.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
if __name__=='__main__':
    main()

