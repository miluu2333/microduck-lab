"""Portable audit of a continuous simulation. Source snapshots copied under 连续任务数据."""
from pathlib import Path
import numpy as np,sys,hashlib,csv,json,math,shutil,os
from pymath_journey import check_sample
if not __debug__:raise SystemExit('Do not disable safety checks with -O')
BASE=Path(__file__).resolve().parent
BUILD=BASE.name=='build'
SRC=BASE.parent/'journey' if BUILD else BASE
DIR=BASE.parent/'交付'/'连续任务数据'if BUILD else BASE
def read(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:
  h=hashlib.sha256()
  while b:=f.read(1024*1024):h.update(b)
  return h.hexdigest()
def js(obj):return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def rows(fp):
 with fp.open('r',encoding='utf-8-sig',newline='')as fp:return list(csv.DictReader(fp))
def columns(fp):
 return np.genfromtxt(fp,names=True,delimiter=',',encoding='utf-8-sig')
def pool(a,n):
 stride=math.ceil(len(a)/n)
 pos=np.arange(0,len(a),stride)
 return dict(stride=stride,lo=np.round(np.minimum.reduceat(a,pos),5).tolist(),hi=np.round(np.maximum.reduceat(a,pos),5).tolist())
def sparse(data,n,extra=()):
 ids=np.arange(0,len(data),max(1,math.ceil(len(data)/n)))
 return np.round(data[np.unique(np.r_[ids,len(data)-1,np.asarray(extra,dtype=int)])],6).tolist()
def item(path,lock,series):
 meta=check_sample(path)
 start=read(path/'start.json')
 assert start['form']==meta['form']and start['seed']==meta['seed']
 seed=start['seed'];form=start['form']
 if start['label']=='held':assert start['lock']==lock
 source,=path.glob('queue_*.npz');cfg=read(source.with_suffix('.json'));act=cfg['transport']
 if start['label']=='held':
  assert act['settings']==read(SRC/'sealed.json')['study']['gaits'][form]
 q=np.loadtxt(source.with_suffix('.queue.csv'),delimiter=',',skiprows=1,dtype=int)
 assert len(q)==act['packets']and np.array_equal(q[:,0],(np.arange(len(q))*200+74)//75)
 assert np.all((q[:,1]-q[:,0]==1)|(q[:,1]-q[:,0]==2))
 assert np.array_equal((q[:,1]-q[:,0])==2,np.random.default_rng(seed+982021).random(len(q))<.2)
 with np.load(source,allow_pickle=False)as a:
  t=a['trace']
  assert len(a['input_frame'])==len(a['target_rad'])==len(t)-1
  assert np.min(t[:,3])>=.075 and np.min(np.cos(t[:,5])*np.cos(t[:,6]))>=.5
 peak=int(np.argmax(abs(t[:,4])))
 phase=meta['prefix'];assessment=meta.get('assessment',{});last=meta.get('controller',{})
 nav=rows(path/'bfs.csv')if (path/'bfs.csv').is_file()else[]
 inf=rows(path/'inference.csv')if (path/'inference.csv').is_file()else[]
 invalid=[r for r in inf if '超时'in r['reason']or'过期'in r['reason']]
 if phase['prefix_valid']:
  assert [p['phase']for p in phase['stages']]==['pivot','approach','inspect','return','settle','idle']
  assert all(b['time_s']>a['time_s']for a,b in zip(phase['stages'],phase['stages'][1:]))
  assert len(nav)==phase['planner_calls']and len(inf)==phase['vlm_calls']
  assert all(float(k['goal_x_m'])==float(k['goal_y_m'])==0 for k in nav)
  assert nav[-1]['reason']=='已到达'
  assert any('SmolVLM'in r['backend']and'mini_vla'in r['backend']for r in inf)
 stages=phase.get('stages',[])
 subpath=path.relative_to(SRC).as_posix()
 key=({'shared':'','pilot':'三路预试/','split':'三路/','review':'三路对准/'}[series])+subpath
 ans=dict(key=key,series=series,stage=start['label'],form=form,seed=seed,
    passed=meta['joint_pass'],prefix_valid=phase['prefix_valid'],reason=phase['reason'],safe=phase.get('safe',False),
    line=meta['line_peak_mm'],signed=float(t[peak,4]),peak_s=float(t[peak,0]),finish=meta['finish_peak_mm'],lap_s=meta['lap_time_s'],
    line_end=meta['lap_end_s'],line_excess=int((abs(t[:,4])>5).sum()),nline=len(t),readings=cfg['processed'],dropped=cfg['dropped'],packets=len(q),
    velocity_peak=float(np.hypot(t[:,8],t[:,9]).max()*1000),p_return=phase.get('pre_dock_radius_mm'),dock=assessment.get('max_mm'),dock_peak_s=assessment.get('peak_relative_s'),
    stop=assessment.get('stop_mm'),end=assessment.get('plus2_mm'),terminal_speed=assessment.get('max_speed_mm_s'),settled_s=assessment.get('stop_s'),
    nfix=assessment.get('window_samples',0),dock_excess=assessment.get('over_limit'),switches=stages,servo_gain=phase.get('kp_tour'),
    controller_reason=last.get('reason'),measured_accept=last.get('accepted'),measured_peak=last.get('max_mm'),nplans=len(last.get('plans',[])),nnav=len(nav),nvlm=len(inf),stale=len(invalid),
    max_latency_ms=max((int(r['ms'])for r in inf),default=None),frames=phase.get('camera_frames'),same_body=bool(phase.get('transition_hashes') and len(set(phase['transition_hashes']))==1),
    trajectory_sha256=sha(source),seconds=float(t[-1,0]),allsteps=len(t))
 chart=dict(lap=sparse(t[:,[0,1,2,4]],1320,[peak]),side=pool(t[:,4],960),rest=[],nav=[],dock=[],approach=[])
 if (path/'inspect_5ms.csv').exists():
  a=columns(path/'inspect_5ms.csv');ans.update(seconds=float(a['time_s'][-1]),allsteps=len(t)+len(a)-1)
  chart['nav']=sparse(np.c_[a['time_s'],a['x_m'],a['y_m']],700)
 if (path/'physics.csv').exists():
  b=columns(path/'physics.csv')
  ans.update(seconds=float(b['time_s'][-1]),allsteps=ans['allsteps']+len(b)-1)
  ans['actual_last']=float(np.hypot(b['x_m'][-1],b['y_m'][-1])*1000)
  z=b[b['window']==1]
  chart['approach']=sparse(np.c_[b['time_s'],b['x_m'],b['y_m']],300)
  chart['dock']=np.round(np.c_[z['relative_s'],z['x_m']*1000,z['y_m']*1000,z['err_mm']],6).tolist()
  assert np.isfinite(b['time_s']).all() and np.isfinite(b['err_mm']).all()
  assert np.max(abs(b['err_mm']-np.hypot(b['x_m'],b['y_m'])*1000))<1e-8
  assert np.max(abs(b['speed_mm_s']-np.hypot(b['world_vx_mm_s'],b['world_vy_mm_s'])))<1e-8
  if len(z):
   assert abs(np.max(z['speed_mm_s'])-ans['terminal_speed'])<1e-7
   assert abs(z['err_mm'][400]-ans['stop'])<1e-8 and abs(z['err_mm'][-1]-ans['end'])<1e-8
   assert len(z)==801 and len(set(meta['dock_transition_hashes']))==1
   assert abs(float(np.hypot(b['x_m'][0],b['y_m'][0]))*1000-ans['p_return'])<1e-6
   r=rows(path/'control.csv')
   assert len(r)>=200 and all(y['phase']=='validate' for y in r[-200:])
   pos=rows(path/'fixes.csv')
   assert all(v['status']=='ok'and float(v['age_ms'])<=140.00001 for v in pos)
   packets=rows(path/'anchor.csv')
   assert all(abs(float(v['due_s'])-float(v['capture_s'])-.06)<1e-7 for v in packets)
   assert all(float(packets[int(tk['latest_id'])]['due_s'])<=float(tk['time_s'])+1e-8 for tk in pos)
 assert abs(ans['seconds']-(ans['allsteps']-1)*.005)<1e-7
 if series in ('split','pilot','review'):
  ss=meta['split']
  assert sha(path/'feed.npz')==ss['feed_sha256']
  with np.load(path/'feed.npz',allow_pickle=False)as pp:
   stamps=pp['time_s'];kp=pp['kp'];curr=pp['previous_A']+.02;volt=pp['voltage']
   assert len(stamps)==ss['real_steps']==ans['allsteps']-1
   assert np.max(abs(stamps-.005*np.arange(len(stamps))))<1e-7
   assert np.all(kp[:len(t)-1]==5.)and np.all(kp[len(t)-1:]==30./7.4)
   i=[0]*5+[2]*4+[1]*5
   sum_i=np.column_stack([curr[:,:5].sum(1),curr[:,9:].sum(1),curr[:,5:9].sum(1)])
   exp=np.maximum(5.4,7.4-.02*np.maximum(sum_i,0.)[:,i]-.05*np.maximum(curr,0.))
   assert np.max(abs(exp-volt))<1e-9 and np.max(abs(sum_i.max(0)-np.asarray(ss['peak_A'])))<1e-8
   vmin=[float(volt[:,np.asarray(i)==ii].min())for ii in range(3)]
   assert np.max(abs(np.asarray(vmin)-np.asarray(ss['branch_min_V'])))<1e-9
   ans.update(vmin=vmin,current=ss['peak_A'],forecast_steps=ss['forecast_steps'])
  if ans['nfix']:
   j0=len(r)-200
   while j0>0 and r[j0-1]['phase']=='precheck':j0-=1
   prev=r[j0:len(r)-200]
   assert 50<=len(prev)<=130 and all(s['phase']=='precheck'for s in prev)
   pos=np.asarray([[float(u['x_observed_m']),float(u['y_observed_m'])]for u in prev[-50:]])*1000
   assert np.linalg.norm(pos[-13:].mean(0)-pos[:13].mean(0))<=.550000001
   assert max(abs(float(u['forward_mm_s']))for u in prev[-20:])<2.
   assert max(float(u['measured_error_mm'])for u in prev[-50:])<=4.4 and float(prev[-1]['measured_error_mm'])<3.4
   ans['still_ticks']=len(prev)

 if BUILD:
  dest=DIR/ans['key'];dest.mkdir(parents=True,exist_ok=True)
  for p in path.iterdir():
   if p.is_file()and p.suffix in ('.json','.csv','.npz'):
    out=dest/p.name
    if not out.exists():shutil.copyfile(p,out)
    assert sha(p)==sha(out),str(out)
 return ans,chart
def group(series):
 global SRC
 SRC=BASE.parent/({'shared':'journey','pilot':'journey_split','split':'journey_final','review':'journey_review'}[series])if BUILD else DIR/({'shared':'','pilot':'三路预试','split':'三路','review':'三路对准'}[series])
 dest=DIR/({'shared':'','pilot':'三路预试','split':'三路','review':'三路对准'}[series])
 if series!='pilot'and not (SRC/'sealed.json').exists():
  if '--preview'in sys.argv and BUILD:return [],[]
  raise FileNotFoundError(SRC/'sealed.json')
 protocol=read(SRC/'sealed.json')if series!='pilot'else dict(tasks=[])
 lock=sha(SRC/'sealed.json')if series!='pilot'else None
 paths=[SRC/'dev'/'ratio'/f'{f}_914' for f in ('walk','roll')]+[SRC/'held'/'ratio'/f'{f}_{s}' for s,f in protocol['tasks']]
 if BUILD:
  dest.mkdir(exist_ok=True)
  support=['journey.py','pymath_journey.py']+{'shared':['campaign.py','sealed.json'],'pilot':['split_core.py','split_campaign.py'],'split':['split_core.py','split_campaign.py','sealed.json','roll_plan.py','replay_mission.py'],'review':['split_core.py','split_campaign.py','sealed.json','roll_plan.py','walk_plan.py','replay_mission.py']}[series]
  for script in support:shutil.copy2(SRC/script,dest/script)
  shutil.copy2(Path(__file__),DIR/Path(__file__).name)
 actual=[];aggregate=[]
 for path in paths:
  if not (path/'summary.json').exists():
   if '--preview' in sys.argv and BUILD:continue
   raise FileNotFoundError(path/'summary.json')
  r,d=item(path,lock,series);actual.append(r);aggregate.append(dict(r,chart=d))
  print(r['key'],r['passed'],r['allsteps'],round(r['line'],4),round(r['dock'],4)if r['dock']is not None else 'incomplete',r['stale'])
 return actual,aggregate
def collect():
 actual=[];aggregate=[]
 for series in ['shared','pilot','split','review']:
  a,b=group(series);actual+=a;aggregate+=b
 if BUILD:
  (DIR/'连续任务汇总.json').write_text(json.dumps(actual,ensure_ascii=False,allow_nan=False,indent=2),'utf8')
  with (DIR/'逐次任务.csv').open('w',encoding='utf-8-sig',newline='')as f:
   w=csv.writer(f);w.writerow('方案 分组 形态 种子 巡线最大绝对偏差_mm 横偏超差点 过线时刻_s 巡线含停车时长_s 过线后最大半径_mm 巡线采样数 关节指令包数 BFS请求次数 视觉决策次数 过期与超时返回数 进入精调前距离_mm 停稳点_mm 两秒后_mm 末四秒最大半径_mm 末四秒超差点 末四秒峰速_mm_s 任务全长_s 完整轨迹点 最后记录距离_mm 精调状态 联合判定 数据目录'.split())
   for r in actual:
    w.writerow([{'shared':'共用','split':'三路改进','pilot':'三路预试','review':'三路对准'}[r['series']],'新样本'if r['stage']=='held'else'开发','步行'if r['form']=='walk'else'滑行',r['seed'],*[r[k]for k in ['line','line_excess','lap_s','line_end','finish','nline','packets','nnav','nvlm','stale','p_return','stop','end','dock','dock_excess','terminal_speed','seconds','allsteps']],r.get('actual_last'),r.get('controller_reason'),'通过'if r['passed']else'未通过',r['key']])
  (BASE/'journey-data.json').write_text(js(aggregate),'utf8')
 else:
  assert js(read(DIR/'连续任务汇总.json'))==js(actual)
  print('PASS. Saved trajectory, phase continuity and joint verdicts reproduced. All cases simulated.')
 return actual
if __name__=='__main__':collect()
