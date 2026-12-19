import FreeCAD as A,Part,MeshPart,json
from pathlib import Path
doc=A.openDocument(str(Path("../FT-Stack.FCStd").resolve()))
d={}
for i,o in enumerate(doc.Objects):
 if hasattr(o,'Shape') or hasattr(o,'Mesh'):
  b=(o.Shape if hasattr(o,"Shape") else o.Mesh).BoundBox
  d[o.Name]=[o.Label,[round(getattr(b,j),4) for j in ("XMin","YMin","ZMin","XMax","YMax","ZMax")]]
Path("objects.json").write_text(json.dumps(d,ensure_ascii=False),encoding="utf8")
print(Part.read(str(Path("../FT-carrier.step").resolve())).BoundBox)

