import hashlib
import json
from pathlib import Path
import sys
import FreeCAD as App

source, target = map(Path, sys.argv[1:])
doc = App.openDocument(str(source))
result = {}
for obj in doc.Objects:
    if not hasattr(obj, 'Shape') or obj.Shape.isNull():
        continue
    if obj.Name.startswith('RobotMesh'):
        continue
    shape = obj.Shape.copy()
    transform = obj.getGlobalPlacement().multiply(obj.Placement.inverse())
    shape.Placement = transform.multiply(shape.Placement)
    b = shape.BoundBox
    data = {'label': obj.Label, 'center_mm': list(b.Center), 'size_mm': [b.XLength,b.YLength,b.ZLength]}
    if hasattr(shape, 'CenterOfMass'):
        data.update(volume_mm3=shape.Volume, com_mm=list(shape.CenterOfMass))
    result[obj.Name] = data
with source.open('rb') as file:
    digest = hashlib.file_digest(file, 'sha256').hexdigest()
target.write_text(json.dumps(dict(source=source.name, sha256=digest, shapes=result), indent=2, ensure_ascii=False), encoding='utf-8')
print(f'Extracted {len(result)} native FreeCAD shapes')
App.closeDocument(doc.Name)
