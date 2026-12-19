import FreeCAD as A
from pathlib import Path
doc=A.openDocument(str(Path("FT-Stack.FCStd").resolve()))
for i,o in enumerate(doc.Objects):
 if hasattr(o,"Shape") or hasattr(o,"Mesh"):
  b=(o.Shape if hasattr(o,"Shape") else o.Mesh).BoundBox
  if i<26 or b.XLength>27:print(o.Name,o.Label,tuple(round(getattr(b,j),2) for j in ("XMin","YMin","ZMin","XMax","YMax","ZMax")))
