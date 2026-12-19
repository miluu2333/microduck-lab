"""Check the three separately recorded regressions without executing the simulator."""
from pathlib import Path
import hashlib,sys,shutil,json,csv,math
import numpy as np
if not __debug__:raise SystemExit('Do not use -O')
B=Path(__file__).resolve().parent
BUILD=B.name=='build'
D=B.parent/'交付'/'连续任务数据'if BUILD else B.parent
R=D/'失败回归'
def sha(p):
 with p.open('rb')as f:
  h=hashlib.sha256()
  while v:=f.read(1024*1024):h.update(v)
  return h.hexdigest()
def js(p):return json.loads(p.read_bytes())
def table(p):
 with p.open('r',encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def item(key,source):
 align=source=='journey_final'
 stage='dev'if key.endswith('_914')else'held'
 old=(D if source=='journey'else D/('三路'if align else'三路预试'))/stage/'ratio'/key;loc=R/key
 if BUILD:
  src=B.parent/'replay'/('align01'if align else'new01')/source/key
  loc.mkdir(exist_ok=True,parents=True)
  for p in src.iterdir():
   if p.suffix in ('.json','.csv'):shutil.copy2(p,loc/p.name)
  log=(B.parent/'journey_review'/('reg-'+key+'-align01.log'))if align else B/('reg-'+key+'-new01.log')
  t=log.read_bytes()
  (loc/'run.txt').write_text('\n'.join(t.decode('utf16'if t.startswith(b'\xff\xfe')else'utf-8-sig').splitlines())+'\n',encoding='utf8',newline='\n')
 r=js(loc/'comparison.json');ref=js(old/'summary.json')
 assert sha(old/'summary.json')==r['original_summary_sha256']
 assert sha(next(old.glob('queue_*.npz')))==r['old_lap_sha256']and sha(old/'post_commands.json')==r['old_rl_sha256']
 core=D/('三路对准'if align else'三路')
 assert sha(core/'split_core.py')==r['controller_sha256'] and sha(core/'roll_plan.py')==r['planner_sha256']
 if align:assert sha(core/'walk_plan.py')==r['walker_sha256']
 lines=(loc/'run.txt').read_text('utf8').splitlines()
 assert lines[0].startswith('AFTER LAP '+ref['prefix']['transition_hashes'][0]+' ')
 assert lines[1].startswith('AFTER INSPECTION '+ref['dock_transition_hashes'][0]+' ')
 assert int(lines[0].split()[-1])+int(lines[1].split()[-1])==r['commands']
 assert ref['joint_pass']==r['old_ok'] and r['hardware_accepted']is False and (align or not r['old_ok'])
 oldpts=table(old/'physics.csv')
 pts=table(loc/'physics.csv')
 for k in ('time_s','x_m','y_m','z_m','yaw_rad','up_z','world_vx_mm_s','world_vy_mm_s','forward_mm_s'):
  assert float(oldpts[0][k])==float(pts[0][k])
 assert abs(r['old_end_mm']-float(oldpts[-1]['err_mm']))<1e-7
 c=table(loc/'control.csv');a=table(loc/'fixes.csv')
 assert len(pts)==1+4*len(c) and len(a)==101+len(c)
 assert all(v['status']=='ok'and float(v['age_ms'])<=140.00001 for v in a)
 assert all(row['phase']=='validate' for row in c[-200:])
 holds=c[-250:-200]
 assert all(row['phase']=='precheck' for row in holds)
 assert max(abs(float(q['forward_mm_s'])) for q in holds[-20:])<2.
 assert max(float(q['measured_error_mm']) for q in holds)<=4.4
 xy=np.array([[float(q['x_observed_m']),float(q['y_observed_m'])]for q in holds])
 assert np.linalg.norm(xy[:13].mean(0)-xy[-13:].mean(0))*1000<=.55
 assert np.max(abs(np.diff([float(q['time_s'])for q in pts])-.005))<1e-8
 assert not any(int(p[k]) for p in pts for k in ['fallen','warning','virtual_contact'])
 window=[p for p in pts if p['window']=='1']
 assert len(window)==801 and window==pts[-801:]
 assert all(abs((n-400)*.005-float(p['relative_s']))<1e-9 for n,p in enumerate(window))
 h=[1000*math.hypot(float(p['x_m']),float(p['y_m']))for p in window]
 v=[math.hypot(float(p['world_vx_mm_s']),float(p['world_vy_mm_s']))for p in window]
 assert abs(max(h)-r['current_max_mm'])<1e-7 and abs(max(v)-r['assessment']['max_speed_mm_s'])<1e-7
 ok=max(h)<=5 and max(v)<5 and r['controller']['accepted']
 assert ok==r['passed'] and r['same_boundaries']
 print(key,len(pts),'end',r['old_end_mm'],'->',h[-1],'new max',max(h),'max speed',max(v),'pass',ok)
 return [key,'三路步行'if align else '开发' if stage=='dev'else'首轮新样本',r['old_reason'],r['old_max_mm'],r['old_end_mm'],r['old_max_speed_mm_s'],max(h),h[-1],max(v),'通过'if ok else'未通过',len(c),len(pts)]
def batch(pairs,name):
 rows=[item(k,t)for k,t in pairs]
 expected=[['形态与种子','来源','原状态','原末段峰值_mm','原最后记录_mm','原末段峰速_mm_s','新末段峰值_mm','新最后记录_mm','新末段峰速_mm_s','复测','精调控制周期数','精调物理点数']]+rows
 f=R/name
 if BUILD:
  shutil.copy2(Path(__file__),R/'verify_replay.py')
  with f.open('w',encoding='utf-8-sig',newline='')as w:csv.writer(w).writerows(expected)
 with f.open('r',encoding='utf-8-sig',newline='')as w:assert list(csv.reader(w))==[[''if x is None else str(x)for x in y]for y in expected]
if __name__=='__main__':
 batch([('walk_844903','journey'),('roll_262741','journey'),('roll_914','journey_split')],'三次回归.csv')
 batch([('walk_'+str(seed),'journey_final')for seed in (341089,761221,640343,970031)],'步行四次回归.csv')

