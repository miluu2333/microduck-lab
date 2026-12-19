import FreeCAD as A, Mesh, Part, json, math
from pathlib import Path
V=A.Vector
base=Path(__file__).resolve().parent
cad=base/'02-CAD'
doc=A.newDocument('Head')
items=[]
def mesh(tag,path,col,grp):
 obj=doc.addObject('Mesh::Feature',tag);obj.Mesh=Mesh.Mesh(str(base/path));items.append([tag,path,col,grp])
def part(tag,shape,col,grp):
 obj=doc.addObject('Part::Feature',tag);obj.Shape=shape
 path='03-Visual/'+tag+'.stl'
 shape.exportStl(str(base/path),.03)
 items.append([tag,path,col,grp])
def rect(tag,x,y,z,t,w,h,col,grp=3):
 part(tag,Part.makeBox(t,w,h,V(x,y-w/2,z-h/2)),col,grp)
def cyl(tag,x,y,z,t,r,col,grp=3):
 part(tag,Part.makeCylinder(r,t,V(x,y,z),V(1,0,0)),col,grp)
(base/'03-Visual').mkdir(exist_ok=True)
mesh('Top','top_head_shell.stl','e3e8de',0)
mesh('Base','bottom_head_shell.stl','163542',0)
mesh('Bill','jaw.stl','f6a028',0)
part('Face',Part.read(str(cad/'01-Face.step')),'243845',1)
part('Carrier',Part.read(str(cad/'02-Carrier.step')),'177e80',2)
# Placeholder solids are for checking space only.
rect('RGB_envelope',5.8,-13.4,0,1.2,24,24,'24313e')
rect('RGB_Seat',7,-13.4,0,2,18,18,'1a2029')
cyl('LensBody',8.9,-13.4,0,5.8,8.1,'171e24')
cyl('Ring',14.7,-13.4,0,1.6,8.5,'303e4c')
cyl('Bezel',16.3,-13.4,0,.55,7.5,'101419')
cyl('Glass',16.85,-13.4,0,.28,5.9,'154369')
cyl('Glass2',17.13,-13.4,0,.1,3.4,'0c192c')
rect('TOF_envelope',5.8,13.4,0,1.2,21,34,'192537')
rect('TOF_RX',7,13.4,4.1,2.6,10,10,'10121b')
cyl('TofLens',9.6,13.4,4.1,1.7,2.6,'313a49')
cyl('TofGlass',11.3,13.4,4.1,.25,1.9,'151932')
rect('TX',7,13.4,13.1,2.1,4,3.5,'fff0ce')
rect('DSP',7,13.4,-6.8,1.5,8,7,'455165')
for i in range(6):
 cyl('PMOD_pin'+str(i),7,13.4+(i-2.5)*2.54,-14,0.5,.72,'e5ab59')
for sign in [-1,1]:
 for i in range(7):
  rect('Pad%s_%d'%('L' if sign<0 else 'R',i),7,13.4+sign*7.7,10-i*3,1,1.6,1.0,'ccbc90')
rect('FPC',-14,-13.4,-14.2,19.8,13,.4,'e5a543',3)
rect('FPC_up',5.45,-13.4,-13,0.35,13,2.8,'e5a543',3)
rect('PMOD_socket',-11.5,13.4,-12.8,17.3,16,6.3,'303848',3)
for i,(y,z) in enumerate([(a,b) for a in [-30,30] for b in [-4.5,4.5]]):
 cyl('Screw'+str(i),-5,y,z,10,1,'7e8c9b',4)
 h=Part.makeCylinder(2.0,1.55,V(5,y,z),V(1,0,0))
 w=[V(5.8,y+.86*math.cos(k*math.pi/3),z+.86*math.sin(k*math.pi/3)) for k in range(6)]
 h=h.cut(Part.Face(Part.makePolygon(w+[w[0]])).extrude(V(1,0,0)))
 part('Cap'+str(i),h,'b8c7cb',4)
 part('NutSpace'+str(i),Part.makeCylinder(2.4,1.8,V(-3.1,y,z),V(1,0,0)).cut(Part.makeCylinder(1.1,2,V(-3.2,y,z),V(1,0,0))),'788697',1)
doc.recompute()
path=cad/'FT-Head-RGBD.FCStd'
doc.saveAs(str(path))
A.closeDocument(doc.Name)
doc=A.openDocument(str(path))
print(len(doc.Objects), doc.Face.Shape.isValid(),doc.Carrier.Shape.isValid(),doc.Face.Shape.Volume)
assert len(doc.Objects)==len(items)
(base/'03-Visual/parts.json').write_text(json.dumps(items,indent=2))

