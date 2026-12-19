from preview76 import *
import shapely as sh
from itertools import combinations
from math import radians,dist,tan
src=read_export('final.epro2')['docs'][pcb]['rows']
def tdbox(td):
 v=td['path']; pt=v[:2];j=2; spans=[]
 while j<len(v):
  if v[j]=='L':j+=1
  a1=0.
  if v[j]=='ARC':
   a1=abs(v[j+1]);assert a1<=180
   j+=2
  e=v[j:j+2];j+=2
  sag=dist(pt,e)*.5*tan(radians(a1/4))
  x,y=pt;X,Y=e
  spans.append(sh.box((min(x,X)-sag)*u,(min(y,Y)-sag)*u,(max(x,X)+sag)*u,(max(y,Y)+sag)*u));pt=e
 m=sh.union_all(spans).convex_hull
 return m
def inspect():
 assert cops['arcs']==cops['pours']==cops['poured']==[]
 obs=[]
 for r in la.loc:
  for q,g in zip(la.a[r]['pads'],la.pads[r]):
   obs.append(('pad',r+'.'+q['padNumber'],q['net'],q['layer'],sh.box(*g.bounds)))
 for q in cops['lines']:
  obs.append(('line',q['primitiveId'],q['net'],q['layer'],sh.LineString([(q['startX']*u,q['startY']*u),(q['endX']*u,q['endY']*u)]).buffer(q['lineWidth']*u/2+.00015,quad_segs=64)))
 for q in cops['vias']:
  obs.append(('via',q['primitiveId'],q['net'],12,sh.Point(q['x']*u,q['y']*u).buffer(q['diameter']*u/2+.00015,quad_segs=64)))
 for k,t in rows('TEARDROP',src).items():
  obs.append(('teardrop',json.loads(k)[1],t['netName'],t['layerId'],tdbox(t)))
 result={}
 for typ,pn,n,l,g in obs:
  if n!=net:continue
  assert typ=='pad'
  circle=pn in ('U2.2','U3.2','U9.2')
  center=sh.Point(g.centroid.x,g.centroid.y)
  def gap_of(h):return center.distance(h)-.762 if circle else g.distance(h)
  gaps=[]
  for ty,ref,nn,ll,h in obs:
   if nn==n or (ll!=l and 12 not in (l,ll)):continue
   gaps.append((round(gap_of(h),6),ty,ref,nn))
  assert min(gaps)[0]>0,(pn,min(gaps))
  rec={}
  for tag,fn in [('nearest',lambda a:True),('GND',lambda a:a[3]=='GND'),('VBAT_3S',lambda a:a[3]=='VBAT_3S'),('DATA',lambda a:a[3]=='DATA'),('DATA_teardrop',lambda a:a[3]=='DATA'and a[1]=='teardrop')]:
   vals=[j for j in gaps if fn(j)]
   if not vals:continue
   dist1,t1,r1,n1=min(vals)
   rec[tag]=dict(gap_mm=dist1,kind=t1,ref=r1,othernet=n1)
  result[pn]=rec
  print(pn,[str((tag,d['gap_mm'],d['ref'])) for tag,d in rec.items()])
 assert sorted(result)==sorted(['U9.2','U3.2','U2.2','U4.18','U5.18','R27.2','R28.2','C2.1'])
 assert all(result[k]['GND']['ref']==k.replace('.2','.3') for k in ['U9.2','U2.2','U3.2'])
 assert {r+'.'+k for r,s in n76.items()for k,x in s.items()if x=='VBAT_3S'}=={'J6.2','F1.1','F2.1','F4.1'}
 save(evidence/'7V4-clearance.json',dict(source=hashfile('final.epro2'),counts=Counter(q[0] for q in obs),metric='Conservative lower bounds on different-net copper gaps in mm. Servo middle pins modeled as 1.524 mm diameter discs. Other pads use bounding boxes. Track and via widths include a 0.00015 mm radial margin. Arc envelope uses chord with sagitta bound. No active pours in CLI. No solder, debris, external contacts, unmodeled copper or mechanical effects included.',readings=result))
if __name__=='__main__': inspect()

