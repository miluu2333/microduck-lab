"""Independent scoring of the 5 ms measurements stored in the workspace. No device or editor calls."""
from pathlib import Path
import hashlib,math,numpy as np,csv,json,sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent if HERE.name=='build' else HERE.parents[1]
OUTPUT=ROOT/'交付'/'精度数据'
EPS=1e-7
LABELS={'optical':'固定光学偏差对照','wire':'三路电压模型新样本','wiredev':'三路电压模型对照','tuned':'7.40 V 视觉新样本','powerdev':'7.40 V 视觉选型','supply':'原参数变电压','rails':'固定新参数变电压','rgb':'6.00 V 联合开发','unseen':'6.00 V 视觉新样本','stress':'6.00 V 定位延迟初版','stress2':'6.00 V 定位延迟改进版','return':'BFS 无偏回放','bias':'BFS 绝对偏置反例','docked':'BFS 出发点校准','drift':'BFS 累计漂移反例','anchor':'BFS 动态参照物','anchor_ref':'BFS 漂移未补偿','obstruction':'BFS 遮挡拒收'}
def readcsv(f):
 with f.open(encoding='utf-8-sig',newline='')as h:return list(csv.DictReader(h))
def pack(q,file):
 q.update(export=file.name,export_sha256=digest(file))
def case_id(path,g):
 # Power trials intentionally share the same filename and random stream.
 if g in ('tuned','powerdev','supply','rails','wire','wiredev','optical'):
  return g+'_'+path.parent.parent.name+'_'+path.parent.name+'_'+path.stem
 return path.stem
def js(path):return json.loads(path.read_text('utf-8-sig'))
def digest(path):
 h=hashlib.sha256()
 with path.open('rb')as f:
  while b:=f.read(1024*1024):h.update(b)
 return h.hexdigest()
def series(e,n=512):
 # Keep the true min and max in each interval. All scores use the unaggregated trajectory.
 stride=max(1,math.ceil(len(e)/n));pos=np.arange(0,len(e),stride)
 lo=np.minimum.reduceat(e,pos);hi=np.maximum.reduceat(e,pos)
 return {'step':stride,'lo':np.round(lo,4).tolist(),'hi':np.round(hi,4).tolist()}
def score(path,group,seal=False):
 m=js(path.with_suffix('.json'))
 with np.load(path,allow_pickle=False)as record:
  cols=list(record['columns']);tr=record['trace']
 assert tr.shape[1]==11 and np.isfinite(tr).all(),path
 t,x,y,z,stored,roll,pitch,yaw,vx,vy,home=tr.T
 assert np.allclose(t,np.arange(len(t))*.005,rtol=0,atol=1e-7)
 assert np.hypot(x[0],y[0])<1e-9
 # Distance from each actual physical sample to the nearest point of the stadium track.
 spine=np.clip(x,-.51,.51)
 e=(np.hypot(x-spine,y-.84)-.84)*1000
 radius=np.hypot(x,y)*1000
 assert np.max(abs(e-stored))<1e-8 and np.max(abs(radius-home))<1e-8
 speed=np.hypot(vx,vy)*1000
 assert abs(max(abs(e))-m['max_mm'])<EPS,(path,max(abs(e)),m['max_mm'])
 # Full revolution around the track's interior + first forward finish crossing.
 phase=np.unwrap(np.arctan2(y-.84,x))
 heading=np.unwrap(yaw)
 crossings=np.flatnonzero((x[1:]>=0)&(x[:-1]<0)&(np.abs(y[1:])<.25)&(phase[1:]-phase[0]>=math.tau-1e-8)&(heading[1:]-heading[0]>math.tau-.48))+1
 complete=len(crossings)>0
 assert complete==m['complete'],path
 k=int(crossings[0])if complete else None
 peak=int(np.argmax(abs(e)));count=int((abs(e)>5).sum())
 assert count==m['exceed_samples']
 late=radius[k:]if complete else np.array([])
 vmax=float(max(speed[-801:]))if len(speed)>=801 else None
 hp=float(max(late))if complete else None
 stop=bool(complete and len(late)>=801 and hp<=5 and vmax<5 and m['stop_pass'])
 result=bool(complete and count==0 and stop and m['success'])
 cond=m.get('conditions',{});tx=m.get('transport',{})
 seed=cond.get('seed',tx.get('seed'))
 label=str(seed)
 if cond:
  d={'ne':'东北','nw':'西北','se':'东南','sw':'西南','nne':'东北','nnw':'西北','sse':'东南','ssw':'西南'}[m['scenario']]
  q={'d5':'5 ms','d10':'10 ms','mix6':'20% 慢包','mix75':'50% 慢包','pulse':'周期慢包'}[m['latency']]
  label=d+' · '+q
 vin=6.
 if group in ('tuned','powerdev','supply','rails','wire','wiredev','optical'):
  plant=js(path.with_suffix('.plant.json'))
  done=js(path.with_suffix('.done.json'))
  vin=plant['vin']
  assert done['trace_sha256']==digest(path) and done['accepted']==result and done['vin']==vin and plant['seed']==seed
  assert plant['step']==.005 and len(plant['names'])==14
  if group=='optical':label={'calibrated':'预校正','uncalibrated':'未校正'}[path.parent.parent.name]+' · '+str(seed)
  if group=='powerdev':label=path.parent.parent.name+' · '+str(seed)
  if group in ('wire','wiredev'):
   n=path.parent.parent.name
   label={'reference':'原共享电阻','split':'三分路','loss':'增加内阻','leftlow':'左低右高','rightlow':'左高右低'}[n]+' · '+str(seed)
  if group in ('supply','rails'):label=f'{vin:.2f} V · {seed}'
 c=dict(id=case_id(path,group),vin=vin,gait=tx.get('settings',m.get('plan')),reason=m['reason'],source=path.relative_to(ROOT).as_posix(),sha256=digest(path),group=group,form=m['form'],label=label,seed=seed,condition=cond,seconds=round(float(t[-1]),5),samples=int(len(e)),peak=abs(float(e[peak])),peak_signed=float(e[peak]),peak_s=round(float(t[peak]),4),rms=float(np.linalg.norm(e)/math.sqrt(len(e))),exceed=count,cross=round(float(t[k]),4)if complete else None,home=hp,final=float(radius[-1]),speed=vmax,home_exceed=int((late>5).sum()),line_ok=bool(complete and not count),stop_ok=stop,passed=result,full=complete,delay=tx.get('mean_packet_delay_ms',m.get('mean_lag_ms')),packets=tx.get('packets',m.get('packets')),line=series(e,640),close=series(late,350)if complete else None,late_samples=len(late),roll=float(np.rad2deg(np.max(np.abs(roll)))),pitch=float(np.rad2deg(np.max(np.abs(pitch)))))
 if group in ('wire','wiredev'):
  power=js(path.with_suffix('.power.json'))
  c['est_current_A']=power['peak_A'];c['est_min_V']=power['branch_min_V']
  assert power['trajectory']['trace_sha256']==c['sha256']
 if 'passes_5ms' in m:assert result==m['passes_5ms'],path
 if tx:assert result==tx['passed'],path
 c.update(processed=m.get('processed'),dropped=m.get('dropped'))
 if seal:
  name=OUTPUT/(c['id']+'-5ms.npz')
  if not name.exists():np.savez_compressed(name,trace=tr,columns=np.array(cols))
  with np.load(name)as a:assert np.array_equal(a['trace'],tr)
  pack(c,name)
 return c
def dock(path,s,group,seal=False):
 r=np.genfromtxt(path,delimiter=',',names=True,encoding='utf-8-sig')
 x,y,t=r['x_m'],r['y_m'],r['relative_s']
 assert len(r)==801 and np.allclose(t,np.linspace(-2,2,801),rtol=0,atol=1e-7)
 radius=1000*np.hypot(x,y)
 assert np.allclose(radius,r['err_mm'],rtol=0,atol=1e-8)
 peak=max(radius)
 assert abs(s['total']['max_mm']-peak)<EPS
 speed=max(r['xy_speed_mm_s']);valid=bool(peak<=5. and speed<5. and not s['total']['unsafe_steps'])
 if seal:(OUTPUT/path.name).write_bytes(path.read_bytes())
 c=dict(id=path.stem,vin=6.,group=group,source=path.relative_to(ROOT).as_posix(),sha256=digest(path),form='roll'if 'roll'in path.stem else 'walk',label='固定偏置 +8 mm'if group=='bias'else'无偏回放',idle=s['idle_mm'],home=float(peak),peak_s=round(float(t[np.argmax(radius)]),5),samples=len(r),seconds=4.,home_exceed=int((radius>5).sum()),at_stop=float(radius[400]),final=float(radius[-1]),speed=float(speed),stop_ok=valid,passed=valid,close=series(radius,801),late_samples=801,export=path.name)
 if seal:pack(c,OUTPUT/path.name)
 return c
def local_dock(row,seal=False,anchor=False):
 base=ROOT/('dock_anchor' if anchor else 'dock_local')/'runs'; case=row['case'];form=row['form']
 group='drift' if case=='drift'else'docked'
 label={'tracked':'带固定标志','uncorrected':'无标志修正','blind':'未知方向 8 mm','fixed':'固定 +8 mm','zero':'零偏置对照','drift':'偏置 8 mm 加时变漂移'}[case]
 path=base/(row['name']+'_physics.csv')
 if anchor:
  group='anchor' if case=='tracked' else 'anchor_ref'
  details=js(base/(row['name']+'.json'))
  assert details['model']['vin_v']==6. and details['assessment']['window_complete']
  row=dict(row,combined_pass=row['demonstrated'],measured_accept=row['controller_accept'],physical_idle_mm=details['assessment']['idle_mm'],physical_peak_mm=row['truth_peak_mm'],over_limit=row['truth_over_5mm'],noise_seed=row['body_seed'])
 a=np.genfromtxt(path,delimiter=',',names=True,encoding='utf-8-sig')
 b=a[a['window']==1]
 assert len(b)==801 and np.allclose(b['relative_s'],np.linspace(-2.,2.,801),atol=1e-7,rtol=0)
 assert np.array_equal(b['index'],a['index'][-801:])
 radius=np.hypot(b['x_m'],b['y_m'])*1000
 speed=np.hypot(b['world_vx_mm_s'],b['world_vy_mm_s'])
 assert np.allclose(radius,b['err_mm'],atol=1e-8,rtol=0)and np.allclose(speed,b['speed_mm_s'],atol=1e-8,rtol=0)
 peak=max(radius);idx=int(np.argmax(radius))
 assert abs(peak-float(row['physical_peak_mm']))<EPS and int(sum(radius>5))==int(row['over_limit'])
 accept=row['measured_accept']=='True'
 ok=bool(accept and peak<=5 and max(speed)<5 and not any(np.any(a[k]) for k in ('fallen','virtual_contact','warning')))
 assert ok==(row['combined_pass']=='True')
 c=dict(id=path.stem,vin=6.,group=group,source=path.relative_to(ROOT).as_posix(),sha256=digest(path),form=form,seed=int(row['noise_seed']),label=label,idle=float(row['physical_idle_mm']),home=float(peak),peak_s=round(float(b['relative_s'][idx]),5),samples=801,seconds=4.,home_exceed=int((radius>5).sum()),at_stop=float(radius[400]),final=float(radius[-1]),speed=float(max(speed)),stop_ok=ok,passed=ok,measured_ok=accept,measured_peak=float(row['measured_peak_mm']),close=series(radius,801),late_samples=801)
 if seal:
  p=OUTPUT/path.name
  p.write_bytes(path.read_bytes());pack(c,p)
 return c
def batches():
 v=ROOT/'vision_trial';a=ROOT/'actuation'/'robust';p=ROOT/'supply_trial';r=ROOT/'supply_roll'
 def find(paths):
  return sorted(f for d in paths for f in d.rglob('queue_*_mix6_*_fusion_jpeg_*.npz')if f.with_suffix('.done.json').exists())
 for group,s in [('wire','replicate'),('wiredev','pilot')]:
  yield group,[path for path in find([ROOT/'supply_branch'/s])if path.with_suffix('.power.json').exists()]
 yield 'optical',find([ROOT/'optical_dynamic'/'calibrated',ROOT/'optical_dynamic'/'uncalibrated'])
 yield 'tuned',find([p/'holdout',r/'holdout'])
 yield 'powerdev',find([p/'development',r/'dev'])
 yield 'supply',find([p/'matched'])
 yield 'rails',find([p/'sensitivity'/'matched',r/'sensitivity'/'matched'])
 for g,b in [('rgb',v),('unseen',v/'holdout'/'runs'),('stress',a/'validation'),('stress2',a/'v2'/'validation')]:
  match='queue_*_mix6_*_fusion_jpeg_*.npz'if g in ('rgb','unseen')else'*.npz'
  yield g,sorted(f for f in b.glob(match)if f.with_suffix('.json').is_file())
def assemble(seal=False):
 result=[]
 if seal:OUTPUT.mkdir(exist_ok=True)
 for g,files in batches():
  batch=[score(f,g,seal)for f in files]
  if batch:print(g,len(batch),sum(z['passed']for z in batch),'worst',round(max(c['peak']for c in batch),4),round(max(c['home'] or 0 for c in batch),4))
  result+=batch
 dockroot=ROOT/'dock_audit'
 for g,n in [('return','summary'),('bias','bias')]:
  meta=js(dockroot/(n+'.json'))['runs']
  for form in ['walk','roll']:
   f=dockroot/('ft_'+form+('_bias'if g=='bias'else'')+'_5ms.csv')
   result.append(dock(f,next(x for x in meta if form in x['key']),g,seal))
 for row in readcsv(ROOT/'dock_local'/'summary.csv'):result.append(local_dock(row,seal))
 anchors=readcsv(ROOT/'dock_anchor'/'summary.csv')
 for r in anchors:
  if r['case']=='occluded':
   assert r['reason']=='anchor_timeout'and r['controller_accept']=='False' and r['samples_5ms']=='0'
   assert r['completion']=='False'and float(r['rejected_age_ms'])>140
  else:result.append(local_dock(r,seal,True))
 if seal:(OUTPUT/'返航参照对照与遮挡.csv').write_bytes((ROOT/'dock_anchor'/'summary.csv').read_bytes())
 assert len({r['id']for r in result})==len(result)
 if seal:
  summaries=[{k:v for k,v in r.items()if k not in ('line','close')}for r in result]
  (OUTPUT/'指标与来源.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2,allow_nan=False),'utf8')
  cn=LABELS
  with (OUTPUT/'逐组指标.csv').open('w',encoding='utf-8-sig',newline='')as f:
   w=csv.writer(f);w.writerow(['测试组','形态','条件','种子','全记录样本数','采样_ms','物理记录_s','过线_s','最大横偏_mm','RMS_mm','横偏超差点数','停车阶段最大距起点_mm','停车超差点数','末帧距起点_mm','末4s最大平面速度_mm_s','联合判定','原始数据','SHA256','仿真电压_V','控制器认可','控制器估算停车峰值_mm','便携数据','便携数据SHA256'])
   for q in result:
    w.writerow([cn[q['group']],'步行'if q['form']=='walk'else'滑行',q['label'],q.get('seed',''),q['samples'],5,q['seconds'],q.get('cross',''),q.get('peak',''),q.get('rms',''),q.get('exceed',''),q['home'],q['home_exceed'],q['final'],q['speed'],'通过'if q['passed']else'未通过',q['source'],q['sha256'],q.get('vin',''),q.get('measured_ok',''),q.get('measured_peak',''),q['export'],q['export_sha256']])
 return result
if __name__=='__main__':
 sealed='--export'in sys.argv
 raw=assemble(sealed)
 if HERE.name=='build':
  (HERE/'precision-data.json').write_text(json.dumps(raw,allow_nan=False,ensure_ascii=False,separators=(',',':')),'utf8')
 print('records',len(raw),'failures',[q['id']for q in raw if not q['passed']][:10])
