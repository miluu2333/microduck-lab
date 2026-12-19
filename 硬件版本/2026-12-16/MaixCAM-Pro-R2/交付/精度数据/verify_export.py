"""Recalculate the numbers in the delivered 5 ms data. Python 3.10+ and NumPy.
No library beyond NumPy, no CAD project, private path, simulator or network required.
All pass labels refer to simulations. The program cannot certify physical hardware.
"""
from pathlib import Path
import hashlib,json,math,csv,sys
from collections import defaultdict
import numpy as np
D=Path(__file__).parent
if D.name=='build':D=D.parent/'交付'/'精度数据'
if not __debug__:raise SystemExit('Do not use -O')
def require(b,message):
 if not b:raise ValueError(str(message))
def equal(a,b):
 if a is None or b is None:require(a==b,(a,b));return
 require(abs(float(a)-float(b))<1e-7,(a,b))
def sha(p):
 with p.open('rb')as f:
  h=hashlib.sha256()
  while t:=f.read(1024*1024):h.update(t)
  return h.hexdigest()
def gen(p):return np.genfromtxt(p,names=True,delimiter=',',encoding='utf-8-sig')
def line(p,d):
 with np.load(p,allow_pickle=False)as a:
  data=a['trace']
  require(data.shape==(d['samples'],11),p)
  require(np.all(np.isfinite(data)),p)
  t,x,y,z,stored,roll,pitch,yaw,vx,vy,r=data.T
  require(abs(t[0])<1e-8 and np.max(abs(np.diff(t)-.005))<1e-8,'clock')
  require(np.hypot(x[0],y[0])<1e-10,'initial position')
  e=(np.hypot(np.maximum(0,abs(x)-.51),y-.84)-.84)*1000
  h=1000*np.hypot(x,y)
  require(np.max(abs(e-stored))<1e-8 and np.max(abs(r-h))<1e-8,'stored metrics')
  equal(np.max(abs(e)),d['peak']);equal(np.sqrt(np.mean(e*e)),d['rms'])
  equal(t[-1],d['seconds']);equal(h[-1],d['final'])
  equal(np.sum(abs(e)>5),d['exceed'])
  # Geometric winding number at a qualifying forward x crossing, separately
  # requiring >= 2π-0.48 heading turn. The full run, including coasting, is used.
  theta=np.unwrap(np.arctan2(y-.84,x));psi=np.unwrap(yaw)
  ix=np.flatnonzero((x[1:]>=0.)&(x[:-1]<0.)&(abs(y[1:])<.25)&
                    (theta[1:]-theta[0]>=math.tau-1e-8)&(psi[1:]-psi[0]>math.tau-.48))+1
  v=1000*max(np.hypot(vx[-801:],vy[-801:]))if len(t)>=801 else None
  equal(v,d['speed'])
  equal(bool(len(ix)),d['full'])
  if len(ix):
   k=ix[0];late=h[k:];equal(t[k],d['cross']);equal(max(late),d['home'])
   equal(len(late),d['late_samples']);equal(sum(late>5),d['home_exceed'])
  else:
   require(d['cross']is None and d['home']is None,'no crossing')
  stationary=bool(len(ix)and len(late)>=801 and max(late)<=5 and v is not None and v<5)
  safe=np.min(z)>=.075 and min(np.cos(roll)*np.cos(pitch))>=.5
  numeric=bool(stationary and max(abs(e))<=5 and safe)
  require((not d['passed'])or numeric,('unexpected pass',p))
  if d['reason']in ('verified','parking_limit','tracking_limit'):require(numeric==d['passed'],('verdict',p))
def dock(p,d):
 r=gen(p)
 if 'window'in r.dtype.names:r=r[r['window']==1]
 require(len(r)==801 and np.max(abs(r['relative_s']-np.linspace(-2.,2.,801)))<1e-8,p)
 require(np.max(abs(np.diff(r['time_s'])-.005))<1e-7,'clock')
 rad=1000*np.hypot(r['x_m'],r['y_m'])
 speed=np.hypot(r['world_vx_mm_s'],r['world_vy_mm_s'])
 require(np.isfinite(rad).all()and np.isfinite(speed).all(),'nonfinite')
 require(np.max(abs(rad-r['err_mm']))<1e-7,p)
 equal(max(speed),d['speed']);equal(max(rad),d['home']);equal(rad[-1],d['final'])
 equal(sum(rad>5),d['home_exceed']);equal(rad[400],d['at_stop'])
 safe=not any(np.any(r[k])for k in ('fallen','virtual_contact','warning'))
 require(bool(max(speed)<5 and max(rad)<=5 and safe and d.get('measured_ok',True))==d['passed'],p)
def run():
 data=json.loads((D/'指标与来源.json').read_bytes());groups=defaultdict(list)
 with (D/'逐组指标.csv').open(encoding='utf-8-sig',newline='')as f:table=list(csv.DictReader(f))
 require(len(table)==len(data)==len({r['id']for r in data})==len({r['export']for r in data}),'missing/duplicate row')
 for row,d in zip(table,data):
  f=D/d['export'];require(f.resolve().is_relative_to(D.resolve()),f)
  require(f.name==row['便携数据']and sha(f)==d['export_sha256']==row['便携数据SHA256'],f)
  require(bool(d['passed'])==(row['联合判定']=='通过'),f)
  if f.suffix=='.npz':line(f,d)
  elif f.suffix=='.csv':dock(f,d)
  else:raise ValueError(f)
  groups[d['group']].append(d)
 for group,rows in groups.items():
  top=lambda col:max((d[col] for d in rows if d.get(col)is not None),default=None)
  metric=lambda col:format(top(col),'.4f')if top(col)is not None else '—'
  print('%-12s %3d/%-3d   lateral %8s   stop %8s' %(group,sum(r['passed'] for r in rows),len(rows),metric('peak'),metric('home')))
 print(len(data),'simulations verified; some negative controls intentionally fail. No physical acceptance.')
if __name__=='__main__':run()

