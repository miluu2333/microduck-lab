from commit3 import *
import math,shapely as sh,numpy as np
from shapely import affinity as af
D=json.load(open('R3/board.json',encoding='utf-8-sig'));a=pcs('sync-stored');B=sh.box;P=sh.Point;u=.0254
board=sh.Polygon([(x*u,y*u)for x,y in D['outline']['points']]);holes=[B(*[d['bbox'][k]*u for k in ['minX','minY','maxX','maxY']])for d in D['copper']['fills'] if d['layer']==12];print('board',board.bounds,board.is_valid,len(holes));fan=B(23.947,5.972,38.947,20.972);keep=B(17.50,10.55,42.50,35.55)
loc={};gg={};pads={};edges=['J6','U7','SW1','U9','U2','U3'];
def rect(r,deg,l):
 c=a[r];d=c['bbox'];v=[(d[k]-c[k[-1].lower()])*u for k in ['minX','minY','maxX','maxY']];g=B(*v);ps=[]
 for m in c['pads']:
  if m['shape'][0]=='POLYGON':
   xy=[v for v in m['shape'][1] if not isinstance(v,str)];ps.append(sh.Polygon([((x-c['x'])*u,(y-c['y'])*u)for x,y in zip(xy[::2],xy[1::2])]).buffer(0));continue
  x=(m['x']-c['x'])*u;y=(m['y']-c['y'])*u;w=m['width']*u/2;h=m['height']*u/2;ps.append(B(x-w,y-h,x+w,y+h))
 def tr(q):
  q=af.rotate(q,-c['rotation'],(0,0));q=af.scale(q,1,-1,origin=(0,0))if c['layer']!=l else q;return af.rotate(q,deg,(0,0))
 return tr(g),[tr(q)for q in ps]
def put(r,x,y,deg=0,l=1):
 g,p=rect(r,deg,l);gg[r]=af.translate(g,x,y);pads[r]=[af.translate(q,x,y)for q in p];loc[r]=(x,y,deg,l)
def th(r):return a[r]['pads'][0]['layer']==12
def obs(r,l):
 for k,g in gg.items():
  if r==k:continue
  if loc[k][3]==l:yield k,g,.17
  elif th(k):
   for p in pads[k]:yield k,p,.28
 for h in holes:yield 'hole',h,.55
 yield 'fan',fan,.35
 if l==1:yield 'keep',keep,.12

def issues():
 for r,g in gg.items():
  l=loc[r][3];probs=[]
  if r not in edges and not board.buffer(-.1).contains(g):probs.append('edge')
  if any(not board.buffer(-.3).contains(p)for p in pads[r]):probs.append('pad-edge')
  for k,o,gap in obs(r,l):
   if g.distance(o)<gap-.001:probs.append(k)
  if probs:print(r,tuple(round(t,2)for t in g.bounds),sorted(set(probs)))
def init():
 for r in ['J1','J2']:put(r,a[r]['x']*u,a[r]['y']*u,a[r]['rotation'],2)
 for r,x,y,ang in [('J6',5.85,14.95,0),('U7',52.4,14.2,90),('SW1',40.55,37.14,180),('U9',1.65,27.7,90),('U2',61,28,270),('U3',21.5,39.2,0),('J7',20.85,12.4,90),('CN16',11.5,38.15,180),('CN15',44.65,11.3,0)]:put(r,x,y,ang,2)
 for j,x in enumerate([12.1,29.9,52.4]):put('RP'+str(j+1),x,43.04,90)
 for r,x,y,ang,l in [('U4',4.65,28.6,0,1),('L1',11.36,28.7,0,1),('U6',45.35,28.65,0,1),('L3',53.9,29.6,0,1),('U5',24,28.8,0,2),('L2',32.25,28.75,0,2),('U1',14.15,10.25,0,1),('U10',44,25.9,180,2),('L4',49.1,25.9,180,2),('C2',47,17.1,0,1)]:put(r,x,y,ang,l)
if __name__=='__main__':
 init();issues();print([(r,tuple(round(t,2)for t in g.bounds))for r,g in gg.items()]);print([(r,[(m['padNumber'],m['net'])for m in a[r]['pads']])for r in ['C13','C12','C20','C23','C33','C14','U4','C10','C17','R10']])

