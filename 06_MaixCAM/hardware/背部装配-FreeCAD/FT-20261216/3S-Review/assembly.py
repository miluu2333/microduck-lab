from design import *
import Mesh
doc=A.openDocument(str(Path("../FT-Stack.FCStd").resolve()))
v=Path('Visual').resolve();v.mkdir(exist_ok=True)
items=[]
def add(o,c,g):
 p=v/(o.Name+".stl")
 MeshPart.meshFromShape(Shape=o.Shape,LinearDeflection=.08,AngularDeflection=.28,Relative=False).write(str(p))
 items.append((o.Name,"Visual/"+p.name,c,g))
def obj(name,label,s,c,g):
 o=doc.addObject('Part::Feature',name);o.Shape=s;o.Label=label;add(o,c,g)
for o in list(doc.Objects):
 n=o.Name
 if not hasattr(o,'Shape') or n in ['Mech','Stack','Maix']:continue
 if n=="Carrier":
  o.Shape=Part.read(str(out/'FT-3S.step'));o.Label="FT · 鹰氪 1800 后背板";assert o.Shape.isValid() and len(o.Shape.Solids)==1
  items.append(("Tray","CAD/FT-3S.stl","1b9298",0))
  continue
 if n.startswith("SpacerAdapter"):
  b=o.Shape.BoundBox.Center
  o.Shape=Part.makeCylinder(2.5,40,V(-94.1,b.y,b.z),V(1,0,0)).cut(Part.makeCylinder(1.55,40,V(-94.1,b.y,b.z),V(1,0,0)))
  o.Label=o.Label.replace("15 mm","40 mm")
 else:
  p=o.Placement;p.Base=p.Base+V(-25,0,0);o.Placement=p
 if n.startswith('S') and not n.startswith(('Spacer','Shim')):color='303641' if n=='SMainPCB' else '637286'
 elif n=='PCB':color='176559'
 elif n=='PartJ6':color='f3ae33'
 elif n.startswith("Spacer"):color='cdad70'
 elif n.startswith("PartC"):color='99a9b5'
 else:color='3a4554'
 add(o,color,3)
def pose(s):
 s.rotate(V(),V(0,1,0),16);s.translate(V(-28.3,0,145.4));return s
obj('Pack','CD3S1800110 · 77 x 34 x 30 · 名义外廓',pose(rect(-34,0,15,-77,0,1.3,2)),'f8ac3b',1)
obj('Liner','绝缘缓冲垫 1 mm',pose(rect(0,1,14,-76,-1,1)),'f5e7c8',1)
obj('FootPad','托底垫 1 mm',pose(rect(-16.5,-.5,14,-78,-77,1,2)),'f5e7c8',1)
for i,z in enumerate([-50,-16]):
 strap=rect(-35,5.2,16.5,z-5,z+5,1.25,2).cut(rect(-34,4.2,15.5,z-6,z+6,.25,2))
 strap=strap.fuse(rect(-36,-34.9,10,z-5,z+5)).removeSplitter()
 obj('Strap'+str(i),'10 mm 软带 · 包络 '+str(i+1),pose(strap),'27344c',2)
for i,k in enumerate(['13b','26b','37b']):
 o=doc.addObject("Mesh::Feature","Ref"+str(i));o.Mesh=Mesh.Mesh(str(Path(k+'.stl').resolve()));o.Label=['原横扣','12-16 左壳','12-16 右壳'][i];items.append([o.Name,k+'.stl','e1e6ed',4])
doc.recompute()
print("centres",doc.PCB.Shape.BoundBox,doc.Carrier.Shape.BoundBox,flush=True)
doc.Label='MicroDuck FT · 3S 1800 试装'
doc.saveAs(str(out/'FT-3S-16deg.FCStd'))
(v/'parts.json').write_text(json.dumps(items,indent=1))
A.closeDocument(doc.Name)
doc=A.openDocument(str(out/'FT-3S-16deg.FCStd'))
print("REOPEN",doc.Carrier.Shape.isValid(),doc.PCB.Shape.BoundBox,doc.Pack.Shape.BoundBox,doc.SpacerAdapter0.Shape.BoundBox,len(doc.Objects))
