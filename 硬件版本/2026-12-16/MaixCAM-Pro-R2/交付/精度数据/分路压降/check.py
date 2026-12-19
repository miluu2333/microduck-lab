"""Portable NumPy-only review. All files are opened read-only. Never imports simulation code."""
from pathlib import Path, PureWindowsPath
from hashlib import sha256
from datetime import datetime
import argparse,csv,math,json,os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[var]='1'
import numpy as np

HERE=Path(__file__).resolve().parent
BASIS=HERE/'basis'
RECORDS=HERE/'records'
PROJECT=HERE.parents[2] if len(HERE.parents)>2 else None
SEAL='f69bb0dce5f7be9f79bfe59acee3424c26c2c9a5b1a857a9b3f09585b2922b6e'
BRANCHES=('left','right','head')
AXES=('left_hip_yaw','left_hip_roll','left_hip_pitch','left_knee','left_ankle',
      'neck_pitch','head_pitch','head_yaw','head_roll',
      'right_hip_yaw','right_hip_roll','right_hip_pitch','right_knee','right_ankle')
IDS=(20,21,22,23,24,30,31,32,33,10,11,12,13,14)
# Declared left, right, head. The actual joint vector has the head in the middle.
SETS=(slice(0,5),slice(9,14),slice(5,9))
GROUP=np.array([0]*5+[2]*4+[1]*5)
PLAN={'walk':'walkhip2','roll':'mean'}
PROFILES={
    'reference':([7.40,7.40,7.40],.100,.000,.000,True),
    'split':    ([7.40,7.40,7.40],.020,.050,.020,False),
    'loss':     ([7.40,7.40,7.40],.050,.100,.020,False),
    'leftlow':  ([7.35,7.45,7.40],.020,.050,.020,False),
    'rightlow': ([7.45,7.35,7.40],.020,.050,.020,False)}
SEEDS=(604213,312523,791363,835237)
FORMS=('walk','roll')
CASES={'pilot':[[tag,f,914] for tag in PROFILES for f in FORMS],
       'replicate':[['split',f,s] for s in SEEDS for f in FORMS]}
COLUMNS='t_s x_m y_m z_m error_mm roll_rad pitch_rad yaw_rad vx_world vy_world distance_home_mm'.split()
POWER_KEYS={'t','duty_previous','motor_A_previous','voltage','rail_A_est'}
EPS=2e-12


def check(ok,why):
    if not ok:raise ValueError(why)


def close(a,b,why,atol=EPS):
    x,y=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    check(x.shape==y.shape,why+' shape')
    gap=np.max(np.abs(x-y))
    check(gap<=atol,f'{why} max absolute mismatch {gap!s}')
    return float(gap)


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def original_path(legacy):
    parts=PureWindowsPath(legacy).parts
    check('..' not in parts and PROJECT is not None,'unsupported original path')
    base='MaixCAM-Pro-R2' if 'MaixCAM-Pro-R2' in parts else 'MicroDuck'
    root=PROJECT if base=='MaixCAM-Pro-R2' else PROJECT.parent.parent/'MicroDuck'
    return root.joinpath(*parts[parts.index(base)+1:])


def metadata(original):
    check(digest(BASIS/'frozen.json')==SEAL,'frozen study SHA256')
    f=read(BASIS/'frozen.json')
    s=f['study']
    check(s['program']==CASES and s['order']==list(BRANCHES) and s['groups']==GROUP.tolist(),'program/grouping')
    check(set(s['parameters'])==set(PROFILES),'scenario set')
    for tag,(v,r,l,i,shared) in PROFILES.items():
        check(s['parameters'][tag]==dict(rail=v,group=r,leaf=l,idle=i,shared=shared),tag+' constants')
    proto=read(BASIS/'protocol.json')['setup']
    check(proto['form']==PLAN and proto['latency']=='mix6' and proto['visual']=='fusion_jpeg','protocol')
    for files in (s['source_sha256'],proto['files']):
        for path,h in files.items():
            short=PureWindowsPath(path).name
            if (BASIS/short).exists():check(digest(BASIS/short)==h,'packaged '+short)
            if original:check(digest(original_path(path))==h,'original '+short)
    if original:
        check(digest(PROJECT/'supply_branch/frozen.json')==SEAL,'source seal')
        check(digest(PROJECT/'vision_trial/holdout/protocol.json')==proto['prior'],'prior protocol')
    walk=read(BASIS/'frozen-walk.json')['case']
    roll=read(BASIS/'sealed.json')
    check(walk['selected']=='b05' and roll['candidate']=='l17','gait selection')
    check(s['gait']=={'walk':walk['settings'],'roll':roll['settings']},'frozen gaits')
    expected={f'supply_branch/{stage}/{tag}/740/queue_{PLAN[form]}_mix6_{seed}_fusion_jpeg_{form}.npz'
              for stage,items in CASES.items() for tag,form,seed in items}
    entries=[r for r in read(HERE.parent/'指标与来源.json') if r['source'].startswith('supply_branch/')]
    index={r['source']:r for r in entries}
    check(set(index)==expected and len(entries)==18,'parent index')
    for root in [RECORDS]+([PROJECT/'supply_branch'] if original else []):
        for suffix in ('.power.npz','.power.json','.done.json'):
            found={'supply_branch/'+p.relative_to(root).as_posix()[:-len(suffix)]+'.npz'
                   for stage in CASES for p in (root/stage).rglob('*'+suffix)}
            check(found==expected,'unexpected or missing '+suffix)
    return f,index


def trajectories(source,row,meta,name,n):
    check(row['export']==row['id']+'-5ms.npz' and Path(row['export']).name==row['export'],'compact filename')
    compact=HERE.parent/row['export']
    check(digest(compact)==row['export_sha256'],'compact trajectory SHA256')
    with np.load(compact,allow_pickle=False) as z:
        tr=z['trace']
        check(z['columns'].tolist()==COLUMNS==meta['columns'],'columns')
    check(tr.shape==(n+1,11) and tr.dtype.kind=='f' and np.isfinite(tr).all(),'5ms matrix')
    t,x,y,z,stored,roll,pitch,yaw,vx,vy,dist=tr.T
    close(t,np.arange(n+1)*.005,'time grid',1e-8)
    check(t[0]==x[0]==y[0]==0 and np.min(z)>.075 and np.min(np.cos(roll)*np.cos(pitch))>.5,'start / posture')
    e=1000*(np.hypot(x-x.clip(-.51,.51),y-.84)-.84)
    home=np.hypot(x,y)*1000
    close(e,stored,'lateral error',1e-8)
    close(home,dist,'distance home',1e-8)
    a=np.unwrap(np.arctan2(y-.84,x))
    head=np.unwrap(yaw)
    idx=np.flatnonzero((x[:-1]<0)&(x[1:]>=0)&(np.abs(y[1:])<.25)&(a[1:]-a[0]>=math.tau-1e-8)&(head[1:]-head[0]>math.tau-.48))+1
    check(len(idx)>0,'directed crossing')
    k=int(idx[0])
    k20=int(meta['lap_samples'])-1
    local=idx[(idx>k20-4)&(idx<=k20)]
    check(k20%4==0 and x[k20-4]<0<=x[k20] and len(local)>0 and n+1-k>=801,'20 ms crossing')
    close([t[k20],home[k20:].max(),home[local[0]:].max()],
          [meta['lap_seconds'],meta['stop_peak_mm'],meta['transport']['peak_radius_5ms_mm']],'local crossing peaks',1e-8)
    peak=float(np.max(abs(e)))
    park=float(np.max(home[k:]))
    speed=float(np.max(1000*np.hypot(vx[-801:],vy[-801:])))
    ok=bool(peak<=5 and park<=5 and speed<5)
    close([peak,park,speed,t[k],home[-1]],[row['peak'],row['home'],row['speed'],row['cross'],row['final']],'parent metrics',1e-8)
    close([peak,park,speed],[meta['max_mm'],meta['transport']['peak_radius_5ms_mm'],meta['last4_speed_mm_s']],'source metrics',1e-8)
    check(meta['exceed_samples']==row['exceed']==np.count_nonzero(abs(e)>5),'off-track counts')
    check(meta['success']==meta['transport']['passed']==row['passed']==ok,'pass declaration')
    check(meta['complete'] and row['full'] and row['samples']==meta['samples']==n+1,'sample declarations')
    return tr,peak,park,speed,ok


def original_trace(rel,row,form,tag,record,ts,arrivals,meta):
    original=PROJECT/rel
    check(digest(original)==row['sha256'],'original trajectory SHA256')
    for suffix in ('.json','.started.json','.power.json','.plant.json','.done.json','.power.npz'):
        check(digest(original.with_suffix(suffix))==digest(record.with_suffix(suffix)),'original copy '+suffix)
    tx=np.loadtxt(original.with_suffix('.queue.csv'),delimiter=',',skiprows=1,dtype=np.int64)
    check(np.array_equal(tx,arrivals),'original send / arrival steps')
    with np.load(original,allow_pickle=False) as z:
        check(np.array_equal(z['trace'],ts) and z['columns'].tolist()==COLUMNS,'compact vs full')
        check(tuple(z['joint_names'])==AXES,'joint order')
        check(np.array_equal(z['input_frame'][:,0],ts[:-1,0]),'sensor clock')
        q=z['target_rad']
        check(q.shape==(len(ts)-1,14) and np.isfinite(q).all(),'command matrix')
        ix=tx[tx[:,1]<len(q),1]
        changed=np.flatnonzero((q[1:]!=q[:-1]).any(axis=1))+1
        check(np.isin(changed,ix).all(),'target changes only on arrivals')
        # Initial target before the first packet is the continuous neutral pose.
        raw=2048-q[ix]*(4096/math.tau)
        close(raw,np.rint(raw),'4096-count targets',1e-9)
        check([round(raw.min()),round(raw.max())]==meta['transport']['counts'],'sent range')
        if tag=='reference':
            src='supply_trial/development/b05/740' if form=='walk' else 'supply_roll/dev/l17/740'
            ref=PROJECT/src/original.name
            check(read(ref.with_suffix('.json'))['transport']['settings']==meta['transport']['settings'],'shared reference gait')
            with np.load(ref,allow_pickle=False) as r:
                for key in ('trace','input_frame','target_rad','frame_step','rgb'):
                    check(np.array_equal(z[key],r[key]),'shared reference '+key)


def case(stage,tag,form,seed,seal,index,original):
    prefix=f'queue_{PLAN[form]}_mix6_{seed}_fusion_jpeg_{form}'
    relative=f'supply_branch/{stage}/{tag}/740/{prefix}.npz'
    path=RECORDS/stage/tag/'740'/prefix
    row=index[relative]
    m,start,b,p,d=[read(path.with_suffix(suffix)) for suffix in
                   ('.json','.started.json','.plant.json','.power.json','.done.json')]
    actual=path.with_suffix('.power.npz')
    key=stage+'_'+tag+'_'+form+'_'+str(seed)
    check(digest(actual)==p['sha256'],'power SHA256 '+key)
    check(p['trajectory']==d and row['sha256']==d['trace_sha256'],'trace declarations '+key)
    check(p['study']==start['study']==SEAL and p['stage']==stage and p['scenario']==start['scenario']==tag,'study declaration')
    check(datetime.fromisoformat(seal['frozen'])<=datetime.fromisoformat(start['at'])<=datetime.fromisoformat(b['start'])<=datetime.fromisoformat(d['end']),'freeze/start/end')
    tx=m['transport']
    check(tx['plan']==PLAN[form] and tx['settings']==row['gait']==seal['study']['gait'][form],'gait settings')
    check(tx['mode']=='mix6' and m['tag']==prefix[:-(len(form)+1)] and m['period']==20,'input mode')
    check(p['seed']==start['seed']==b['seed']==tx['seed']==row['seed']==seed and p['form']==m['form']==row['form']==form,'seed/form')
    check(row['group']==('wiredev' if stage=='pilot' else 'wire'),'pilot vs replicate')
    check(b['step']==.005 and b['vin']==row['vin']==d['vin']==7.4 and d['reproduction'] is None,'voltage/step')
    check(b['source']==digest(BASIS/'1910_m6.json') and b['protocol']==digest(BASIS/'protocol.json'),'model/protocol SHA')
    known=p['model']
    motor=read(BASIS/'1910_m6.json')
    check(known['kt']==motor['kt'] and known['R']==motor['R'] and known['kt']>0 and known['R']>0,'motor constants')
    check(tuple(known['names'])==tuple(b['names'])==AXES and tuple(tx['ids'])==IDS,'axis names & IDs')
    rail,Rg,Ri,idle,shared=PROFILES[tag]
    nominal=np.asarray(rail)[GROUP]
    close(known['bound'],nominal*motor['kt']/motor['R'],'per-axis torque cap')
    close(b['torque_bound_nm'],7.4*motor['kt']/motor['R'],'original pre-instrument cap')
    expected_rep={k:True for k in ('trace','input_frame','target_rad','frame_step','rgb')} if shared else None
    check(p['reproduced']==expected_rep,'reference declaration')
    n=p['steps']
    ts,peak,park,speed,ok=trajectories(relative,row,m,key,n)
    check(d['complete'] and d['accepted']==ok,'done acceptance')
    close([d['max_mm'],d['home_mm']],[peak,park],'done metrics',1e-8)
    ticks=np.arange(n)
    send=ticks[(ticks*75//200)!=((ticks-1)*75//200)]
    slow=np.random.default_rng(seed+982021).random(len(send))<.20
    recv=send+1+slow
    check(tx['packets']==row['packets']==len(send) and tx['slow_packets']==slow.sum(),'packet declaration')
    close(tx['mean_packet_delay_ms'],5.*np.mean(recv-send),'mean transport delay')
    check(0<=tx['max_quant_ticks']<=.5,'rounding declaration')
    if original:original_trace(relative,row,form,tag,path,ts,np.column_stack((send,recv)),m)
    with np.load(actual,allow_pickle=False) as z:
        check(set(z.files)==POWER_KEYS,'power arrays')
        t,u,w,v,obs=[z[k] for k in ('t','duty_previous','motor_A_previous','voltage','rail_A_est')]
    check(np.array_equal(t,ts[:-1,0]) and obs.shape==(n,3) and u.shape==w.shape==v.shape==(n,14),'power time and shape')
    check(all(np.isfinite(x).all() for x in (u,w,v,obs)) and np.max(abs(u))<=1+EPS,'finite and duty')
    check(not u[0].any() and not w[0].any(),'uninitialized previous step')
    check(np.all(np.abs(w)*known['kt']<=np.array(known['bound'])+EPS),'motor torque bound')
    # Records already contain t-1 operands. The very first row has no past torque.
    signed=u*w
    net=signed+idle
    grouped=np.column_stack([net[:,j].sum(axis=1) for j in SETS])
    errI=close(obs,grouped,'net branch current')
    if shared:
        common=7.40-.100*np.maximum(net.sum(axis=1),0.)
        pred=np.repeat(common[:,None],14,axis=1)
    else:
        pred=nominal-Rg*np.maximum(grouped[:,GROUP],0.)-Ri*np.maximum(net,0.)
    np.maximum(5.4,pred,out=pred)
    errV=close(v,pred,'14 terminal voltages')
    check(np.all((v>=5.4-EPS)&(v<=nominal+EPS)),'voltage clamp')
    # Detect an accidental additional shift or absolute-value treatment.
    check(np.max(np.abs(pred[:-1]-v[1:]))>1e-7 and np.any(signed<0),'timing/sign negative control')
    floor=[pred[:,j].min() for j in SETS]
    for field,value in [('peak_A',grouped.max(axis=0)),('average_A',grouped.mean(axis=0)),
                        ('minimum_A',grouped.min(axis=0)),('branch_min_V',floor)]:
        close(p[field],value,'summary '+field)
    close(row['est_current_A'],grouped.max(axis=0),'parent current')
    close(row['est_min_V'],floor,'parent voltage')
    overview=dict(key=key,cross5_s=row["cross"],cross20_s=m["lap_seconds"],steps=n,seconds=ts[-1,0],passed=ok,peak_mm=peak,post5_mm=park,speed4_mm_s=speed,
            max_error_A=errI,max_error_V=errV,min_A_total=net.sum(axis=1).min(),peak_A_total=net.sum(axis=1).max(),
            negative_supply_steps=int((net.sum(axis=1)<0).sum()),power_sha256=p['sha256'],raw_sha256=row['sha256'],
            compact_sha256=row['export_sha256'],compact='../'+row['export'])
    rails=[]
    axes=[]
    for k,j in enumerate(SETS):
        load=grouped[:,k]
        raw=signed[:,j]
        h,l=np.unravel_index(pred[:,j].argmin(),pred[:,j].shape)
        rails.append(dict(key=key,stage=stage,scenario=tag,form=form,seed=seed,branch=BRANCHES[k],
            nominal_V=rail[k],group_ohm=Rg,leaf_ohm=Ri,idle_A_per_axis=idle,shared=shared,
            min_V=floor[k],max_drop_mV=1000*(rail[k]-floor[k]),vmin_s=t[h],vmin_axis=AXES[j.start+l],
            peak_A=load.max(),peak_s=t[load.argmax()],mean_A=load.mean(),min_A=load.min(),
            neg_steps=int((load<0.).sum()),min_no_idle_A=raw.sum(axis=1).min(),
            neg_no_idle_steps=int((raw.sum(axis=1)<0.).sum()),neg_axis_steps=int((raw<0.).sum()),
            worst_axis_no_idle_A=raw.min(),min_axis_A=net[:,j].min()))
        for i in range(j.start,j.stop):
            axes.append(dict(key=key,branch=BRANCHES[k],index0=i,id=IDS[i],name=AXES[i],
                min_duty=u[:,i].min(),max_duty=u[:,i].max(),min_motor_A=w[:,i].min(),max_motor_A=w[:,i].max(),
                min_signed_A=signed[:,i].min(),max_signed_A=signed[:,i].max(),
                neg_signed_steps=int((signed[:,i]<0).sum()),negative_net_steps=int((net[:,i]<0).sum()),
                min_V=pred[:,i].min(),max_V=pred[:,i].max()))
    return overview,rails,axes


FILES=('trials.csv','branches.csv','axes.csv')


def compute(original):
    seal,index=metadata(original)
    tables=[[],[],[]]
    for stage,items in CASES.items():
        for tag,form,seed in items:
            summary,branches,axes=case(stage,tag,form,seed,seal,index,original)
            tables[0].append(summary)
            tables[1].extend(branches)
            tables[2].extend(axes)
    check([len(t) for t in tables]==[18,54,252],'coverage')
    return tables


def check_tables(tables):
    for filename,computed in zip(FILES,tables):
        with (HERE/filename).open(encoding='utf-8-sig',newline='') as f:
            stored=list(csv.DictReader(f))
        check(len(stored)==len(computed),filename+' count')
        for a,b in zip(stored,computed):
            check(a.keys()==b.keys(),filename+' header')
            for field,value in b.items():
                if isinstance(value,(np.floating,float)):
                    close(float(a[field]),value,filename+' '+field,1e-9)
                else:check(a[field]==str(value),filename+' '+field)


def package_members():
    return sorted([f for root in (RECORDS,BASIS) for f in root.rglob('*') if f.is_file()]+
                  [HERE/name for name in (*FILES,'check.py')])


def main():
    p=argparse.ArgumentParser(description='Read-only branch voltage and trajectory audit')
    p.add_argument('--source',action='store_true',help='also read the original project files, dependencies and full trajectories')
    args=p.parse_args()
    hashes=read(HERE/'sha256.json')
    check(set(hashes)=={f.relative_to(HERE).as_posix() for f in package_members()},'package member list')
    for rel,h in hashes.items():check(digest(HERE/rel)==h,'SHA256 '+rel)
    trials,rails,axes=compute(args.source)
    check_tables([trials,rails,axes])
    n=sum(t['steps'] for t in trials)
    print('PASS: 18 runs, 54 branches, 252 axis summaries,',n,'intervals,',14*n,'axis-voltage samples')
    print('max absolute discrepancies: A',max(t['max_error_A'] for t in trials),
          'V',max(t['max_error_V'] for t in trials))
    print('trajectory gates:',sum(t['passed'] for t in trials),'/ 18')
    for tag in PROFILES:
        for branch in BRANCHES:
            g=[r for r in rails if r['scenario']==tag and r['branch']==branch]
            print('%-9s %-5s n=%2i min_V=%.8f peak_A=%.8f min_A=%.8f neg_steps=%d'%(
                tag,branch,len(g),min(r['min_V'] for r in g),max(r['peak_A'] for r in g),
                min(r['min_A'] for r in g),sum(r['neg_steps'] for r in g)))
    if args.source:print('Original sources and full trajectory hashes, 14-axis command records, queues and shared references: PASS')
    else:print('Portable check used the parent compact traces and stored full-trajectory digests.')


if __name__=='__main__':main()
