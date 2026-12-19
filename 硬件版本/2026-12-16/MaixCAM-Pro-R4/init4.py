import sys,math,itertools,collections,json,csv,os
from pathlib import Path
import shapely as sh,numpy as np
from shapely import affinity as aff
import functools
root=Path(__file__).parent.resolve()
r2=root.parent/'MaixCAM-Pro-R2'; r3=root.parent/'MaixCAM-Pro-R3'
def read(n):return json.loads(Path(n).read_text('utf-8-sig'))
def save(n,v):Path(n).write_text(json.dumps(v,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
D=read('board.json');cc=read('parts.json')['result']['components'];a={c['designator']:c for c in cc}
mil=u=.0254
fixed=set('J1 J2 J7 U9 U2 U3 U1 C1 R1 R2 R3 R4 R7 R17 R18 J6 SW1 CN15 CN16 U7'.split())
orig={r:(c['x']*u,c['y']*u,round(c['rotation'])%360,c['layer']) for r,c in a.items()}
B=sh.box;P=sh.Point;keys=['minX','minY','maxX','maxY']
board=sh.Polygon([(x*u,y*u) for x,y in D['outline']['points']])
holes=[P(x,y).buffer(2.48) for x in (3.073241,59.551354) for y in (2.510305,43.584387)]
fan=B(23.946901,5.9715,38.946901,20.9715)
zone=B(*[D['copper']['regions'][0]['bbox'][k]*u for k in keys])
loc={};gg={};pads={};boardkeep=board.buffer(-.22);padkeep=board.buffer(-.42)
traces=[(w['layer'],w['net'],sh.LineString([(w[t+'X']*u,w[t+'Y']*u)for t in ['start','end']]).buffer(w['lineWidth']*u/2)) for w in D['copper']['lines']]
thru=list(D['copper']['vias'])
@functools.lru_cache(None)
def rect(r,deg,l):
 c=a[r];d=c['bbox'];v=[(d[k]-c[k[-1].lower()])*u for k in keys];g=B(*v);ps=[]
 for m in c['pads']:
  if m['shape'][0]=='POLYGON':
   xy=[v for v in m['shape'][1] if not isinstance(v,str)];ps.append(sh.Polygon([((x-c['x'])*u,(y-c['y'])*u)for x,y in zip(xy[::2],xy[1::2])]).buffer(0));continue
  x=(m['x']-c['x'])*u;y=(m['y']-c['y'])*u;w=m['width']*u/2;h=m['height']*u/2
  if m['shape'][0]=='ELLIPSE' and abs(w-h)<.001:ps.append(P(x,y).buffer(w))
  else:ps.append(B(x-w,y-h,x+w,y+h))
 def tr(q):
  q=aff.rotate(q,-round(c['rotation']),(0,0));q=aff.scale(q,1,-1,origin=(0,0))if c['layer']!=l else q;return aff.rotate(q,deg,(0,0))
 return tr(g),[tr(q)for q in ps]
def put(r,x,y,deg=0,l=1):
 g,p=rect(r,deg,l);gg[r]=aff.translate(g,x,y);pads[r]=[aff.translate(q,x,y)for q in p];loc[r]=(x,y,deg,l)
def setat(d):
 for r,t in d.items():put(r,*t)
def th(r):return a[r]['pads'][0]['layer']==12
def pad(r,num):return next(p for m,p in zip(a[r]['pads'],pads[r]) if m['padNumber']==str(num))
def pos(r,n):return np.array(pad(r,n).centroid.coords[0])
def dist(r,n,z,m):return round(float(np.linalg.norm(pos(r,n)-pos(z,m))),2)
def group(n):
 for i in [1,2,3]:
  if n in [f'J{i+2}',f'U{i+3}',f'F{i}',f'L{i}',f'RP{i}',f'R{26+i}',f'R{19+2*i}',f'R{20+2*i}']+[f'R{5+i*3+j}' for j in range(3)]+[f'C{10*i+j}' for j in range(8)]:return i
 return 4
def metrics():
 for i in [1,2,3]:
  U='U'+str(i+3);L='L'+str(i);R='R'+str(i+26);C='C'+str(i*10+4);J='J'+str(i+2);s=['U9','U2','U3'][i-1]
  print(U,[(k,dist(*v))for k,v in [('SW',(U,13,L,1)),('LC',(L,2,C,1)),('LR',(L,2,R,1)),('RC',(R,1,C,1)),('RJ',(R,2,J,1)),('JU',(J,1,s,2)),('S+',(R,1,U,17)),('S-',(R,2,U,18)),('vin',(U,7,'C'+str(i*10+3),1)),('lo',(U,10,'R'+str(i*3+5),1))]])
def show():
 for r,(x,y,ang,l) in sorted(loc.items(),key=lambda v:(v[1][3],-v[1][1])):
  desc=' '.join(f"{m['padNumber']}:{m['net']}@{q.centroid.x:.1f},{q.centroid.y:.1f}"for m,q in zip(a[r]['pads'],pads[r]) if m['net'] and m['net']!='GND')
  print(f"{r:4} {l} @{x:5.2f},{y:5.2f} {ang:3} {','.join(f'{d:.2f}'for d in gg[r].bounds)} {desc}")
setat(orig)
if __name__=='__main__':
 print(thru)
 show()
 metrics()

