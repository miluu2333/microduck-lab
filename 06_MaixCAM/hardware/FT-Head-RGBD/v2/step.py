from pathlib import Path
import FreeCAD as App,Part,Mesh
cd=Path(__file__).resolve().parent/'02-CAD'
m=Mesh.Mesh(str(cd/'01-Face.stl'))
s=Part.Shape()
s.makeShapeFromMesh(m.Topology,0.0001)
print('face',len(s.Shells),s.isClosed(),s.isValid())
if len(s.Shells)==1 and s.Shells[0].isClosed():
 solid=Part.makeSolid(s.Shells[0]).removeSplitter()
 print(solid.Volume,solid.isValid())
 if solid.isValid() and abs(solid.Volume-float(__import__("json").loads((cd.parent/"print.json").read_text())["01-Face"]["volume_mm3"]))<1:
  solid.exportStep(str(cd/'01-Face.step'))
  obj=Part.read(str(cd/'01-Face.step'))
  print('reimport',obj.isValid(),obj.Volume,len(obj.Solids))


