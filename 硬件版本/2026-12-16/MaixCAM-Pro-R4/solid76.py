import FreeCAD as App, Part,json,hashlib,os,math,time,gc
from pathlib import Path
root=Path(__file__).resolve().parent
r2=root.parent/'MaixCAM-Pro-R2'
me=root.parents[1]/'2026-12-15/EasyDuck-review/ME'
read=lambda p:json.loads(Path(p).read_text('utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
V=App.Vector
params=read(root/'fit76-input.json')
assert sha(root/params['source'])==params['sha']
objs=params['objects']
def bd(s):
 b=s.BoundBox
 return [b.XMin,b.YMin,b.ZMin,b.XMax,b.YMax,b.ZMax]
def envelope(m,z0,dx=0,dy=0):
 x,y,X,Y=m['bbox'];h=m['height'];rad=m['radius']
 if rad:return Part.makeCylinder(rad,h,V((x+X)*.5+dx,(y+Y)*.5+dy,z0))
 return Part.makeBox(X-x,Y-y,h,V(x+dx,y+dy,z0))
def carrier():
 src=me/'carrier.brp'
 face=Part.Shape();face.read(str(src))
 bb=bd(face);X0=-69.1
 out={'source':src.name,'sha':sha(src),'bounds':bb,'topPlane':X0,'check':{}}
 for r,m in objs.items():
  if m['layer']!=1:continue
  h=m['height'];x,y,X,Y=m['bbox']
  q=Part.makeBox(h,Y-y,X-x,V(X0,23.048947-Y,96+x))
  g=bb[0]-X0-h
  out['check'][r]={'gapToPlane':round(g,4),'commonVolume':round(abs(face.common(q).Volume),5) if g<0 else 0.0}
 print('Top - min gap to bracket plane',min((v['gapToPlane'],r)for r,v in out['check'].items()),flush=True)
 (root/'support76.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
def test(file):
 rev='60174'if '60174'in file.name else '60173'
 fsha=sha(file);assert fsha==read(r2/'fit'/('solid_'+rev+'.json'))['sha256']
 print('load',rev,flush=True)
 shape=Part.read(str(file)); solids=shape.Solids
 anchor=read(r2/'io/official-step-anchors.json')[file.name]
 x0,y0,z0,x1,y1,z1=anchor['Board']
 own=[]
 for i,s in enumerate(solids):
  x,y,z,X,Y,Z=bd(s)
  if Z<1.199 or X<x0 or Y<y0 or x>x1 or y>y1:continue
  if max(map(abs,(x,y,z,X,Y,Z)))>200:continue
  tag='PCB' if abs(x-x0)<.01 and abs(y-y0)<.01 and abs(X-x1)<.01 else 's'+str(i)
  own.append((tag,s,(x-x0,y-y0,z,X-x0,Y-y0,Z)))
 report=dict(source=file.name,sha=fsha,objectsTotal=len(solids),objectsChecked=len(own),boardDatum=anchor['Board'],variants={})
 for kind,z in [('short',13.30),('stack',23.96215),('gap23',z1+23.)]:
  distance=z-z1
  check={};limit=999;item=None
  for r,m in objs.items():
   if m['layer']!=2 or r in ('J1','J2'):continue
   x,y,X,Y=m['bbox'];h=m['height'];g=z-h
   local=[(tag,s,b)for tag,s,b in own if min(X,b[3])>max(x,b[0]) and min(Y,b[4])>max(y,b[1])]
   if not local:print('missing',r);raise ValueError
   top=max(b[5]for t,s,b in local)
   pack=envelope(m,g,x0,y0)
   coll=[]
   for t,s,b in local:
    if b[5]<=g+.00001:continue
    vol=abs(s.common(pack).Volume)
    if vol>.0001:coll.append([t,round(vol,6)])
   check[r]={'overlap_mm3':round(sum(e[1]for e in coll),5),'intersections':coll,'box_gap':round(g-top,5)}
   if g-top<limit:limit=g-top;item=r
  report['variants'][kind]={'clearance':round(distance,6),'minBoxGap':round(limit,6),'limiting':item,'results':check}
  print(rev,kind,round(distance,4),len(check),item,round(limit,4),{r:round(v['overlap_mm3'],4)for r,v in check.items() if v['overlap_mm3']>0},flush=True)
 (root/('mainboard-'+rev+'.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
if __name__=='__main__':
 carrier()
 for file in sorted((r2/'io').glob('*6017*.step')):test(file);gc.collect()
