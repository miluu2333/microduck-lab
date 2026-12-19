"""Reconstruct lap, inspection and terminal windows from physical samples only."""
from pathlib import Path
import numpy as np,json,math,sys
def check_sample(where):
 out=Path(where)
 info=json.loads((out/'summary.json').read_text('utf8'))
 path,=out.glob('queue_*.npz')
 with np.load(path,allow_pickle=False)as data:
  track=data['trace']
  assert track.shape[1]==11 and np.all(np.isfinite(track))
  t,x,y,z,e,roll,pitch,yaw,vx,vy,h=track.T
  assert abs(t[0])<1e-9 and np.max(abs(np.diff(t)-.005))<1e-8
  assert np.hypot(x[0],y[0])==0. and np.max(abs(h-np.hypot(x,y)*1000))<1e-7
  dist=(np.hypot(np.maximum(abs(x)-.51,0.),y-.84)-.84)*1000
  assert np.max(abs(dist-e))<1e-8 and abs(max(abs(dist))-info['line_peak_mm'])<1e-7
  raw=np.unwrap(np.arctan2(y-.84,x));turn=np.unwrap(yaw)
  cross=np.flatnonzero((x[:-1]<0)&(x[1:]>=0)&(abs(y[1:])<.25)&(turn[1:]-turn[0]>math.tau-.48)&(raw[1:]-raw[0]>=math.tau-1e-9))+1
  if len(cross):
   k=cross[0]
   assert abs(max(h[k:])-info['finish_peak_mm'])<1e-8
  safety=np.min(z)>=.075 and np.min(np.cos(pitch)*np.cos(roll))>=.5
  ok=bool(safety and len(cross)>0 and len(t)-cross[0]>=801 and max(abs(dist))<=5 and max(h[cross[0]:])<=5 and max(np.hypot(vx[-801:],vy[-801:])*1000)<5)
  assert ok==info['line_ok']
 def csv(name):
  return np.genfromtxt(out/(name+'.csv'),names=True,delimiter=',',encoding='utf-8-sig')
 def continuity(a,b):
  assert not np.any(~np.isfinite(a['time_s']))
  assert np.max(abs(np.diff(a['time_s'])-.005))<1e-8
  for key,val in zip(['time_s','x_m','y_m','z_m','yaw_rad','world_vx_mm_s','world_vy_mm_s'],b):
   assert abs(a[key][0]-val)<1e-8,(key,a[key][0],val)
  return not any(a[k].any()for k in ('fallen','warning','virtual_contact'))
 navsafe=accepted=False
 if (out/'inspection.json').exists():
  a=csv('inspect_5ms')
  navsafe=continuity(a,(t[-1],x[-1],y[-1],z[-1],yaw[-1],vx[-1]*1000,vy[-1]*1000))
  assert navsafe==info['prefix']['safe'] and len(set(info['prefix']['transition_hashes']))==1
 if info['prefix']['prefix_valid']:
  assert info['prefix']['planner_calls'] and info['prefix']['vlm_calls']
  b=csv('physics');assert len(set(info['dock_transition_hashes']))==1
  stopsafe=continuity(b,[a[k][-1]for k in ('time_s','x_m','y_m','z_m','yaw_rad','world_vx_mm_s','world_vy_mm_s')])
  window=b[b['window']>0]
  if len(window):
   assert len(window)==801 and np.max(abs(window['relative_s']-np.linspace(-2,2,801)))<1e-8
   radius=1000*np.hypot(window['x_m'],window['y_m'])
   assert abs(max(radius)-info['assessment']['max_mm'])<1e-8
   speed=np.hypot(window['world_vx_mm_s'],window['world_vy_mm_s'])
   accepted=bool(stopsafe and max(radius)<=5 and max(speed)<5 and info['controller']['accepted'])
 assert bool(ok and navsafe and accepted)==info['joint_pass']
 assert info['hardware_accepted'] is False
 return info
if __name__=='__main__':
 for p in sorted(Path(__file__).parent.rglob('summary.json')):
  a=check_sample(p.parent);print(p.parent,a['joint_pass'])

