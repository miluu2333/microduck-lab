import sys
from pathlib import Path
import FreeCAD as App
root=Path(sys.argv[1]); doc=App.openDocument(str(root/'MicroDuck-MaixCAM-Pro-Rear-Mount.FCStd'))
for con in ('LayoutJ3','LayoutJ4','LayoutJ5','LayoutJ6','LayoutJ7','LayoutJ8','LayoutJ9','LayoutJ11','LayoutJ12','LayoutJ13','LayoutJ14','LayoutC2'):
    obj=doc.getObject(con); ab=obj.Shape.BoundBox
    result=[]
    for base in doc.MaixCAM.Group:
        if not hasattr(base,'Shape'): continue
        bb=base.Shape.BoundBox
        if not ab.intersect(bb): continue
        volume=0
        for solid in base.Shape.Solids:
            if ab.intersect(solid.BoundBox): volume+=obj.Shape.common(solid).Volume
        if volume>0.001: result.append((base.Name,round(volume,3)))
    print(con,result,flush=True)
