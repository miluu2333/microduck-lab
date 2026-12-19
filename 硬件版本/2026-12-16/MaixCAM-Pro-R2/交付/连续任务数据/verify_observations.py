"""Only saved records, standard Python. Recalculate every terminal received marker and robot observation, including rejected outcomes. No commands."""
import json,sys,math,csv,random,shutil,hashlib
from pathlib import Path
if not __debug__:raise SystemExit('Do not use -O')
HERE=Path(__file__).resolve().parent
BUILD=HERE.name=='build'
BASE=HERE.parent/'交付'/'连续任务数据'if BUILD else HERE
def js(p):return json.loads(p.read_bytes())
def rows(p):
 with p.open('r',encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def eq(x,y,tol=1e-10):
 assert math.isfinite(float(x))and math.isfinite(float(y))and abs(float(x)-float(y))<=tol,(x,y)
def read_noise(p,randomizer,t,sigma):
 return tuple(v+.001*(b+d*max(t,0.)+randomizer.gauss(0.,sigma))for v,b,d in zip(p,(8.,0.),(.10,-.08)))
def calculate(folder,info):
 cfg=info['config'];assert cfg['case']=='tracked'and cfg['form']==info['form']
 assert cfg['body_seed']==info['seed']+1000001 and cfg['anchor_seed']==info['seed']+2000003
 assert cfg['marker_world_m']==[.32,-.042]and cfg['body_sigma_mm']==.35 and cfg['anchor_sigma_mm']==.50
 assert cfg['offset_mm']==[8.,0.]and cfg['common_drift_mm_s']==[.10,-.08]
 assert (cfg['interval_ms'],cfg['delay_ms'],cfg['first_capture_ms'])==(50,60,-3000)
 marker=random.Random(cfg['anchor_seed']);body=random.Random(cfg['body_seed'])
 packets=rows(folder/'anchor.csv');fixes=rows(folder/'fixes.csv');control=rows(folder/'control.csv');phys=rows(folder/'physics.csv')
 assert len(phys)==1+4*len(control)and len(fixes)==len(control)+101
 positions=[]
 for i,row in enumerate(packets):
  t=(i*50-3000)/1000.;assert int(row['seq'])==i and int(row['received'])==1
  eq(row['capture_s'],t);eq(row['due_s'],t+.06)
  x,y=read_noise((.32,-.042),marker,t,.5);eq(row['x_m'],x);eq(row['y_m'],y)
  positions.append((x,y))
 home=tuple(float(info['home'][v])for v in ('x','y'))
 latest=-1;errors=[];raw=[];values=[];worst=0.
 for i,row in enumerate(fixes):
  t=float(row['time_s']);assert row['used']=='1'and row['status']=='ok'
  if i<100:
   eq(t,(i-100)*.02)
   pose=(0.,0.);heading=speed=0.
  else:
   ground=phys[(i-100)*4]
   eq(t,ground['time_s']);pose=tuple(float(ground[k])for k in ('x_m','y_m'))
   heading=math.radians(round(math.degrees(float(ground['yaw_rad']))*10)/10)
   speed=round(float(ground['forward_mm_s'])*10)/10000
  x,y=read_noise(pose,body,t,.35)
  eq(row['yaw_rad'],heading);eq(row['forward_m_s'],speed)
  eq(row['raw_x_m'],x);eq(row['raw_y_m'],y)
  while latest+1<len(packets) and float(packets[latest+1]['due_s'])<=t+1e-8:latest+=1
  age=t-float(packets[latest]['capture_s'])
  assert latest>=7 and latest==int(row['latest_id']) and age<=.14+1e-8 and t-float(packets[latest-7]['capture_s'])<=.5+1e-8
  eq(row['age_ms'],age*1000,1e-7);worst=max(worst,age)
  xx,yy=(v-math.fsum(p[k]for p in positions[latest-7:latest+1])/8 for k,v in enumerate([x,y]))
  eq(row['x_m'],xx);eq(row['y_m'],yy)
  if i<100:values.append((xx,yy))
  else:
   errors.append(math.dist(pose,(xx-home[0],yy-home[1]))*1000)
   raw.append(math.dist(pose,(x,y))*1000)
  if i>100:
   command=control[i-101];eq(command['time_s'],t)
   eq(command['x_observed_m'],xx);eq(command['y_observed_m'],yy)
   eq(command['yaw_rad'],heading);eq(command['forward_mm_s'],speed*1000)
   eq(command['measured_error_mm'],1000*math.dist(home,(xx,yy)),1e-7)
 for j in range(2):eq(home[j],math.fsum(p[j] for p in values)/100.)
 assert latest==len(packets)-1
 return [len(positions),len(fixes),len(control),round(worst*1000,6),round(max(raw),6),round(max(errors),6)]
def verify():
 table=js(BASE/'连续任务汇总.json')
 result=[]
 for d in table:
  folder=BASE/d['key'];info=js(folder/'summary.json')
  if not info['prefix']['prefix_valid']:
   assert not (folder/'physics.csv').exists()
   continue
  result.append([d['key'],d['series'],d['stage'],d['form'],d['seed']]+calculate(folder,info))
 for file in sorted((BASE/'失败回归').glob('*/comparison.json')):
  folder=file.parent;ref=js(file)
  segments=ref['source'].replace('\\','/').split('/')
  parent={'journey':'','journey_split':'三路预试','journey_final':'三路'}[segments[0]]
  orig=BASE/parent/Path(*segments[1:]);info=js(orig/'summary.json')
  result.append([folder.relative_to(BASE).as_posix(),'replay','regression',info['form'],info['seed']]+calculate(folder,info))
 out=BASE/'定位观测复核.csv'
 expected=[['来源','方案','阶段','形态','种子','标志帧数','机身测量数_含起点','精调指令数','最大观测年龄_ms','未经修正的机身测量最大误差_mm','相对定位复算最大误差_mm']]+result
 if BUILD:
  shutil.copy2(Path(__file__),BASE/'verify_observations.py')
  with out.open('w',encoding='utf-8-sig',newline='')as f:csv.writer(f).writerows(expected)
 with out.open('r',encoding='utf-8-sig',newline='')as f:assert list(csv.reader(f))==[[str(x)for x in row]for row in expected]
 print('Verified',len(result),'terminal sets including regressions,',sum(r[5] for r in result),'marker frames,',sum(r[6]for r in result),'body fixes.')
 for tag in ['shared','split','review']:
  data=[r for r in result if r[1]==tag and r[2]=='held']
  if data:print(tag,len(data),[max(a[k]for a in data)for k in (-3,-2,-1)])
if __name__=='__main__':verify()

