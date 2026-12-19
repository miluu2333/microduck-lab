from base6 import *
from edit6 import nlist,pd
import shapely as sh
from shapely.affinity import translate,rotate
out=here.parent/'MaixCAM-Pro-模块预览'
snap=read('look9b.json');net=nlist('look9-net.json')
u=.0254
def mm(x):return round(x*u,4)
def loc(o):return mm(o['x']),mm(o['y'])
def box(o):return [mm(o['bbox'][k])for k in ['minX','minY','maxX','maxY']]
def center(x,y,w,h):return sh.box(x-w/2,y-h/2,x+w/2,y+h/2)
def shiftpt(x,y,ang):
 c,s=round(math.cos(math.radians(ang))),round(math.sin(math.radians(ang)));return round(c*x-s*y,4),round(s*x+c*y,4)
pts=[(mm(x),mm(y))for x,y in snap['outline']['points']];outline=sh.Polygon(pts).buffer(0)
holes=[]
for o in snap['copper']['fills']:
 x,y,X,Y=box(o);holes.append([round((x+X)/2,3),round((y+Y)/2,3),round((X-x)/2,3)])
keys=['ic','L','sh','in1','in2','bulk','out','cer','br','bc','ru','rd','rp']
ref={'A':dict(zip(keys,'U4 L1 R27 C11 C12 C17 C14 C15 R8 C10 R9 R10 RP1'.split())),'B':dict(zip(keys,'U5 L2 R28 C21 C22 C27 C24 C25 R11 C20 R12 R13 RP2'.split()))}
cs={v['designator']:v for v in snap['components']}
assert set(cs)==set(net)
def propose(l):
 a=l=='A';sy=-1 if a else 1
 x=29.56 if a else 29.75;y=29.82 if a else 34.0
 data=dict(ic=(x,y,180),L=(20.68 if a else 20.85,29.02 if a else 34,270 if a else 90),sh=(12.04 if a else 11.95,29 if a else 34.28,0),
 in1=(x+2.28,y+4.59*sy,90 if not a else 270),in2=(x+2.28,y+7.25*sy,90 if not a else 270),bulk=(39.47,31.10,0)if a else (44.85,35.05,0),
 out=(26.35,40.46,270)if a else (16.6,22.4,90),cer=(18.2,37,180)if a else (12,28.85,90),
 br=(x-1.28,y+4.5*sy,180),bc=(x-2.76,y+4.5*sy,180),
 ru=(31.32,34.05,90)if a else (x-.05,y-4.56*sy,180),rd=(28.82,34.05,270)if a else (x-1.6,y-4.56*sy,180),rp=(36.05,38.1,0)if a else (29.05,25.48,180))
 return {ref[l][k]:list(v)for k,v in data.items()}
targets=propose('A')|propose('B')
def get(k,updated):
 v=cs[k];x0,y0=loc(v);x,y,da=targets[k] if updated and k in targets else (x0,y0,0)
 a,b,A,B=box(v);ba,bb=shiftpt((A+a)/2-x0,(B+b)/2-y0,da);w,h=A-a,B-b
 if da%180:w,h=h,w
 pads=[]
 for p in v['pads']:
  assert p['net']==pd(net)[k].get(p['padNumber'],'')
  xx,yy=loc(p);dx,dy=shiftpt(xx-x0,yy-y0,da)
  if 'width'in p:
   pw,ph=mm(p['width']),mm(p['height'])
  elif p['shape'][0]=='POLYGON':
   ar=[i for i in p['shape'][1]if type(i)!=str]
   X=[mm(j) for j in ar[::2]];Y=[mm(j)for j in ar[1::2]]
   pw,ph=max(X)-min(X),max(Y)-min(Y)
   dx,dy=shiftpt((min(X)+max(X))/2-x0,(min(Y)+max(Y))/2-y0,da)
  else:pw,ph=.6,.6
  if da%180:pw,ph=ph,pw
  pads.append([p['padNumber'],p['net'],round(x+dx,4),round(y+dy,4),round(pw,3),round(ph,3),int(p['layer']==12),p['shape'][0]])
 props=net[k]['props']
 return dict(r=k,x=x,y=y,layer=v['layer'],rot=(v['rotation']+da)%360,b=[round(i,3)for i in (x+ba,y+bb,w,h)],pads=pads,val=props.get('Value')or v['device'],mpn=v['device'],fp=props['FootprintName'],code=props.get('Supplier Part',''))
def group(updated):return {r:get(r,updated)for r in cs}
def footprint(c):
 if c['r']in ['C17','C27']:return sh.Point(c['x'],c['y']).buffer(4.13)
 if c['r']in ['C14','C24']:return sh.union_all([center(c['x'],c['y'],10.56,10.56)]+[center(*p[2:6]).buffer(.09) for p in c['pads']])
 return center(*c['b'])
def check(d,pr=True):
 obs=[]
 for k,v in d.items():
  obs.append((k,v['layer'],footprint(v)))
  for p in v['pads']:
   if p[6]:obs.append((k+'.'+p[0],3-v['layer'],center(*p[2:6]).buffer(.1)))
 for j,(x,y,r)in enumerate(holes):
  for l in [1,2]:obs.append(('hole'+str(j),l,sh.Point(x,y).buffer(r)))
 errs=[];gap=[]
 for i,(k,l,g) in enumerate(obs):
  if k.split('.')[0] not in targets:continue
  if not outline.contains(g):errs.append((k,'outline'))
  gap.append((round(outline.boundary.distance(g),3),k,'edge'))
  for j,(n,ll,h)in enumerate(obs):
   if l!=ll or k.split('.')[0]==n.split('.')[0]or (j<i and n.split('.')[0]in targets):continue
   dist=g.distance(h)
   if g.intersects(h):errs.append((k,n,round(g.intersection(h).area,3)))
   gap.append((round(dist,3),k,n))
 if pr:print(errs,sorted(gap)[:14])
 return errs,sorted(gap)
d=group(True);old=group(False)
if __name__=='__main__':
 check(d);print('old');check(old)
 for k in ['C11','C21','L1','L2','C14','C24','R27','R28','RP1','RP2','C10','R8']:
  print(k,d[k]['b'],[(p[0],p[2],p[3])for p in d[k]['pads']])

