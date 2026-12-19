import sys,math,collections,os,json,hashlib,csv,zipfile,itertools
from collections import defaultdict,Counter
from pathlib import Path
import shapely as sh, numpy as np
from shapely import affinity as aff
from shapely.geometry import box as B,Point as P,LineString as LS,Polygon as Poly
root=Path(__file__).resolve().parent
R4=root.parent/'MaixCAM-Pro-R4'
def read(n):return json.loads(Path(n).read_text('utf-8-sig'))
def save(n,o):Path(n).write_text(json.dumps(o,ensure_ascii=False,indent=1)+'\n','utf-8')
def sha(n):return hashlib.sha256(Path(n).read_bytes()).hexdigest()
pr='a4b16487bf9f45ee9432eb75375280d4'
pcb='23c5256d99aa8861'
d=read('before.json')
assert d['semanticSha256']==read(R4/'final.json')['semanticSha256']
c=d['copper'];u=.0254;scale=1/u
A={k['designator']:k for k in read('before-parts.json')['result']['components']}
board=Poly([(x*u,y*u) for x,y in d['outline']['points']])
bounds=board.bounds
kers=['minX','minY','maxX','maxY']
def bb(box):return B(*(box[k]*u for k in kers))
holes=[]
for m in c['fills']:
 assert m['layer']==12
 gc=bb(m['bbox']);holes.append(gc.centroid.buffer((gc.bounds[2]-gc.bounds[0])/2,quad_segs=60))
layers=(1,15,16,2)
def layer(l):return layers if l==12 else (l,)
def footprint(m):
 x=m['x']*u;y=m['y']*u;w=m.get('width',0)*u/2;h=m.get('height',0)*u/2
 if m['shape'][0]=='POLYGON':
  pts=m['shape'][1];v=[v for v in pts if not isinstance(v,str)];return Poly([(a*u,b*u)for a,b in zip(v[::2],v[1::2])]).buffer(0)
 if m['shape'][0]=='ELLIPSE':return aff.scale(P(x,y).buffer(1,quad_segs=48),w,h)
 return B(x-w,y-h,x+w,y+h)
pads={};geo={};nets=defaultdict(list);names={};ly={};pos={};own={}
for r,b in A.items():
 for m in b['pads']:
  k=r+'.'+m['padNumber']
  if k in pads:k+='b'
  assert k not in pads
  own[k]=r;pads[k]=m;geo[k]=footprint(m)
  net=m['net']or ''
  names[k]=net;nets[net].append(k)
  ly[k]=m['layer'];pos[k]=(round(u*m['x'],5),round(u*m['y'],5))
def mm(p):return pos[p]if type(p)==str else p
def nums(p):return ','.join(str(round(float(v),3))for v in p)
def show(keys=None):
 for n,ks in sorted(nets.items()):
  if n==''and not keys:continue
  if keys and n not in keys:continue
  print(n, ' '.join(f'{k}{"T"if ly[k]==1 else "B"if ly[k]==2 else "H"}({nums(pos[k])})'for k in sorted(ks)))
def traces(n=None):
 for i,m in enumerate(c['lines']):
  if n and m['net']not in n:continue
  print(i,m['net'],m['layer'],m['lineWidth'],nums([m[k]*u for k in ['startX','startY','endX','endY']]))
def brief(rs):
 for r in rs.split():
  print(r,'L'+str(A[r]['layer']), ' '.join(f"{k.split('.')[1]} {names[k]} [{nums(geo[k].bounds)}]"for k in sorted(pads)if own[k]==r))
if __name__=='__main__':
 print(len(pads),len(nets),Counter(v['shape'][0]for v in pads.values()),[k for k,m in pads.items()if m['specialPad']])
 print([(k,nums(pos[k]),nums(geo[k].centroid.coords[0]))for k in pads if geo[k].centroid.distance(P(pos[k]))>.01])
 print(Counter(m['net']for m in c['lines']),c['vias'])
 show()


