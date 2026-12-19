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
names=['PCB','Shim','Fan','Carrier','SMainPCB','SMaixFasteners']+[f'Spacer{prefix}{j}'for prefix in ('Maix','Adapter')for j in range(4)]
pieces={name:shape(name)for name in names}
out={}
for n,s in pieces.items():
 b=list(map(lambda x:round(x,5),bounds(s)))
 holes=cyl(s)if n not in ('Carrier',) else []
 print(n,b,holes[:10],flush=True)
 out[n]=dict(bbox=b,holes=holes)
shim=Part.read(str(M/"Fan15-shim.step"))
shim.Placement=pieces['Shim'].Placement
# Check STEP vertex bounds independently before using the original FreeCAD BREP.
import re
step=(M/'FT-carrier.step').read_text('utf8')
pts={int(a):tuple(float(z)for z in b.split(','))for a,b in re.findall(r"#(\d+)\s*=\s*CARTESIAN_POINT\(\s*''\s*,\s*\(([^)]+)\)\s*\);",step)}
verts=[pts[int(a)]for a in re.findall(r"VERTEX_POINT\(\s*''\s*,\s*#(\d+)\s*\)",step)]
assert len(verts)>1000
vb=[f(k)for f in (min,max)for k in zip(*verts)]
carrier=pieces["Carrier"]
assert max(abs(u-v)for u,v in zip(vb,bounds(carrier)))<.002
out["step_vertices"]=dict(vertex_count=len(verts),vertex_bbox=vb)
out["source_check"]={"carrier_step_bbox":bounds(carrier),"shim_step_bbox":bounds(shim),"shim_step_holes":cyl(shim),"carrier_brep_volume":pieces['Carrier'].Volume}
out["wire_check"]={}
g=json.loads((HERE/'wires.json').read_text('utf8'))
for key,o in g['wires'].items():
 x,y,z,t,b,w=o["world"]
 wire=Part.makeCylinder(g['diameter']/2,w-z,V((x+t)/2,(y+b)/2,z),V(0,0,1))
 out["wire_check"][key]={"carrier_x_lower_bound":round(vb[0]-x-g["diameter"],4),"nearest_spacer":min((round(wire.distToShape(s)[0],4),k)for k,s in pieces.items()if k.startswith("Spacer")),"fan":round(wire.distToShape(pieces["Fan"])[0],4)}
 print(key,out["wire_check"][key],flush=True)
(HERE/'mount-stack.json').write_text(json.dumps(out,indent=1),encoding='utf8')

