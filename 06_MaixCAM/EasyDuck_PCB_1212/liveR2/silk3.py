from fans3 import *
d=json.load(open('R3/review2.json'));labels=[m for m in d['silk']if m['Kind']=='string' or m['Key']=='Designator'];assert len(labels)==95
walls={1:[],2:[]};usable=board.buffer(-.28);targets={'FAN 15x15':(31.45,22.4),'EasyDuck R3':(31.45,30),'LEFT':(3,23),'RIGHT':(59,23),'HEAD':(20,36),'SERVO 7.4V':(29,38)}
for l in [1,2]:
 walls[l]=[h.buffer(.38).envelope for h in holes]+[fan.buffer(.2).envelope]
 for r,g in gg.items():
  if loc[r][3]==l:walls[l].append(g)
  elif th(r):walls[l].extend(pads[r])
for m in labels:
 box=m['BBox'];m['w']=(box['MaxX']-box['MinX'])*u;m['h']=(box['MaxY']-box['MinY'])*u;m['dx']=(m['X']-box['MinX'])*u;m['dy']=(m['Y']-box['MinY'])*u

def audit(ds):
 stats=[];P2={1:[],2:[]};
 for m in ds['silk']:
  if not (m['Kind']=='string' or m['Key']=='Designator'):continue
  l=m['Layer']-2;g=B(*[m['BBox'][k]*u for k in ('MinX','MinY','MaxX','MaxY')]);r=m['Text'];
  if not board.buffer(-.15).contains(g):stats.append((r,'edge'))
  if any(g.distance(z)<.08 for z in walls[l]):stats.append((r,'part/hole'))
  if any(g.distance(z)<.08 for z in P2[l]):stats.append((r,'label'))
  P2[l].append(g)
 return stats
if __name__=='__main__':
 print('before',len(audit(d)));steps=[];placed={1:[],2:[]};drift=[]
 for m in sorted(labels,key=lambda q:(q['Kind']!='string',q['Layer'],-q['w'])):
  r=m['Text'];l=m['Layer']-2;w,h=m['w'],m['h'];tar=targets[r]if r in targets else gg[r].centroid.coords[0];xx,yy=np.meshgrid(np.arange(max(.4,tar[0]-15),min(62.26-w,tar[0]+15),.17),np.arange(max(.4,tar[1]-15),min(45.75-h,tar[1]+15),.17));xx=xx.ravel();yy=yy.ravel();ok=np.ones(len(xx),dtype=bool)
  for z in walls[l]+placed[l]:
   x1,y1,x2,y2=z.bounds;gap=.16;ok&=(xx+w<x1-gap)|(xx>x2+gap)|(yy+h<y1-gap)|(yy>y2+gap)
  xx=xx[ok];yy=yy[ok];dist=np.hypot(xx+w/2-tar[0],yy+h/2-tar[1]);
  for i in np.argsort(dist):
   x,y=xx[i],yy[i];g=B(x,y,x+w,y+h)
   if not usable.contains(g):continue
   placed[l].append(g);drift.append((round(float(dist[i]),2),r));steps.append(('pcb.silk.set',dict(primitiveIds=[m['ID']],x=round(float((x+m['dx'])/u),4),y=round(float((y+m['dy'])/u),4))));break
  else:raise ValueError(r)
 print(len(steps),sorted(drift,reverse=True)[:12]);book('labels',steps)
