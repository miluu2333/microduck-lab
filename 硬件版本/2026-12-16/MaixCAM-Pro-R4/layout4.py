from power4 import *
from shapely import STRtree
import math
before=deepcopy(a);old_orig=orig.copy()
def startup(pth=None,arr=None):
 a.clear();pads.clear();gg.clear();loc.clear();rect.cache_clear()
 if pth:
  rows=read(pth)['result']['components']
  a.update({c['designator']:c for c in rows})
 else:
  for r,v in n1.items():
   a[r]=deepcopy(before[added.get(r,r)])
   for m in a[r]['pads']:m['net']=v[m['padNumber']]
   a[r]['designator']=r
 orig.clear();orig.update({r:(c['x']*u,c['y']*u,round(c['rotation'])%360,c['layer'])for r,c in a.items()})
 setat(orig)
 if arr:setat(arr)
def center(r,x,y,d=None,l=None):
 d=orig[r][2] if d==None else d
 l=orig[r][3]if not l else l
 q=rect(r,d,l)[0].centroid
 put(r,round(x-q.x,4),round(y-q.y,4),d,l)
def where():
 return {r:tuple(p) for r,p in loc.items() if any(abs(x-y)>0.0001 for x,y in zip(p,old_orig.get(r,(-100,-100,-100,-100))))}
def fix():
 for r,x in zip(['J3','J4','J5'],['U9','U2','U3']):
  put(r,3.60,round(pos(x,2)[1],4),270,1)
def fillcheck(s=None):
 return s or set(loc.keys())
def faults(focus=None,include_fixed=False,alligs=False):
 ss=fillcheck(focus)
 issues=[]
 def issue(r,j,v=None):
  if include_fixed or r not in fixed or (j in loc and j not in fixed):
   issues.append((r,j,round(float(v),3) if v!=None else ''))
 for r in sorted(ss):
  g=gg[r];l=loc[r][3]
  if r not in fixed:
   if not boardkeep.contains(g):issue(r,'edge')
   if not all(padkeep.contains(q) for q in pads[r]):issue(r,'edge-pad')
   if g.distance(fan)<.24999:issue(r,'fan',g.distance(fan))
   if g.distance(zone)<.17:issue(r,'prohibited',g.distance(zone))
   if min(g.distance(h)for h in holes)<.169999:issue(r,'mount',min(g.distance(h)for h in holes))
  for z in sorted(ss):
   if z<=r:continue
   if loc[z][3]==l:
    gap=g.distance(gg[z])
    if gap<.23999:issue(r,z,gap)
   else:
    for f,t in [(r,z),(z,r)]:
     if not th(f):continue
     gap=min(q.distance(gg[t]) for q in pads[f])
     if gap<.39999:issue(f,t,gap)
  if r in fixed:continue
  for v in thru:
   p=P(v['x']*u,v['y']*u).buffer(v['diameter']*.5*u)
   if g.distance(p)<.2:issue(r,'via/body',g.distance(p))
  for tl,n,t in traces:
   if l!=tl and not th(r):continue
   if g.distance(t)>.2:continue
   gap=min(q.distance(t) for q in pads[r])
   if gap<.15999:issue(r,'track/'+n,gap)
 return sorted(set(issues))
def display(tag='view4',names=None):
 from draw import render
 save(tag+'.json',where())
 h=[x for x in gg if names and x not in names]
 hold={r:(gg.pop(r),pads.pop(r)) for r in h}
 for s in (1,2):render(tag+str(s)+'.png',s,15)
 for r,(g,v)in hold.items():gg[r]=g;pads[r]=v
def assess():
 def mm(r,n,z,m):
  return [dist(r,n,z,m),round(pad(r,n).distance(pad(z,m)),2)]
 report={}
 for k in (1,2):
  U='U'+str(k+3);L='L'+str(k);R='R'+str(k+26);C='C'+str(k*10);rx='R'+str(k*3+5);hi='R'+str(k*3+6);lo='R'+str(k*3+7)
  c=lambda n:'C'+str(k*10+n)
  report[U]={
   'SW':mm(U,13,L,1),'L-Cout':mm(L,2,c(4),1),'L-Ccer':mm(L,2,c(5),1),'L-R':mm(L,2,R,1),'R-Cout':mm(R,1,c(4),1),
   'CSP':mm(U,17,R,1),'CSN':mm(U,18,R,2),'FB':mm(U,16,hi,1),'div':mm(U,16,lo,1),'trim':mm(lo,2,'RP'+str(k),1),
   'BST':mm(U,10,rx,1),'R-Cbst':mm(rx,2,C,1),'Cbst-SW':mm(C,2,U,12),'C13':mm(U,7,c(3),1),
   'CinA':mm(U,7,c(1),1),'CinB':mm(U,7,c(2),1),'Fuse':mm('F'+str(k),2,U,7),'bat':mm('J6',2,'F'+str(k),1)}
 return report
def assembly(pose=True):
 h=read(r2/'fit/parts.json')['parts']
 screen={}
 for sk in ['60173','60174']:
  s=read(r2/'fit'/('solid_'+sk+'.json'))
  objs=[(tag,sh.box(*b[:2],*b[3:5]),b[-1])for tag,b in s['objects'] if b[5]>1.20]
  table={}
  for r,g in gg.items():
   if loc[r][3]!=2 or r in ['J1','J2']:continue
   ht=h[added.get(r,r)]['h']
   if r in ('C14','C24','C2','C17','C27',*added):g=g.centroid.buffer(5.0 if r in ['C14','C24'] else 3.15)
   obs,t=max([(z,q)for q,shape,z in objs if g.intersects(shape)]+[(1.20015,'PCB')])
   table[r]={'height':ht,'blocker':t,'maxZ':round(obs,5),'gap_12.10':round(13.3-ht-obs,4),'gap_22.76':round(23.96215-ht-obs,4),'gap_23.0': round(24.20015-ht-obs,4)}
  screen[sk]=table
  if pose:print(sk,'tight at 12.1',sorted((v['gap_12.10'],r)for r,v in table.items() if v['gap_12.10']<.5),'tightest at 22.76',min((v['gap_22.76'],r)for r,v in table.items()))
 return screen
if __name__=='__main__':
 startup();fix();print(faults());print('J pos',[loc[r]for r in ('J3','J4','J5')]);print(assess())
