"""Read FT-Stack shapes in memory. No changes to original CAD files."""
from step_check import *
from zipfile import ZipFile
from xml.etree import ElementTree as ET
F=ZipFile(M/'FT-Stack.FCStd')
props={o.attrib['name']:{p.attrib['name']:p[0].attrib for p in o.findall('Properties/Property')if p.attrib['name'] in ('Shape','Placement')}for o in ET.fromstring(F.read('Document.xml')).findall("ObjectData/Object")}
def shape(key):
 a=props[key];q=Part.Shape();q.importBrepFromString(F.read(a['Shape']['file']).decode("utf-8"))
 pose=a["Placement"];q.Placement=A.Placement(V(*[float(pose['P'+k])for k in 'xyz']),A.Rotation(*[float(pose["Q"+str(k)])for k in range(4)]))
 return q
def cyl(s):
 out=[]
 for f in s.Faces:
  c=f.Surface
  if c.__class__.__name__!='Cylinder' or abs(c.Axis.x)<.9999:continue
  a,b,w,x,y,z=bounds(f)
  ob=[round(n,5)for n in (c.Center.z-96,23.048947336906-c.Center.y,c.Radius*2,a,x)]
  if ob not in out:out.append(ob)
 return out
out={}
for n in ("SMaixFasteners","SMainPCB","PCB","SMaixShield","SMaixH2"):
 if n not in props:continue
 s=shape(n)
 print(n,len(s.Solids),flush=True)
 print([p for p in cyl(s)if p[2]>1.4 and (p[0]<5 or p[0]>56)and (p[1]<5 or p[1]>41)][:20],flush=True)
 if n=="SMaixFasteners":
  for k in s.Solids:
   print(tuple(round(a,3) for a in bounds(k)),round(k.Volume,4),len(k.Faces),flush=True)
 if n not in ("SMaixFasteners","SMainPCB"):continue
 res=[]
 for x in (3.07324,59.55135):
  for y in (2.5103,43.58439):
   t=-93.1 if n=="SMaixFasteners" else -94.1
   radii=[]
   for dx,dy in ((1,0),(0,1),(-1,0),(0,-1)):
    a=Part.makeLine(V(t,23.048947-y,96+x),V(t,23.048947-y+dy*3.25,96+x+dx*3.25))
    b=s.section(a)
    radii.append(sorted(round((q.Point-V(t,23.048947-y,96+x)).Length,5)for q in b.Vertexes))
   print((x,y),radii,flush=True)
   res.append([x,y,t,radii])
 out[n]=res
(HERE/'corner-seat.json').write_text(json.dumps(out,indent=1),encoding='utf8')

