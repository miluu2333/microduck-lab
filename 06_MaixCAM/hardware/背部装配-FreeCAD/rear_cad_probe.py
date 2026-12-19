from pathlib import Path
import FreeCAD as A, Mesh, Part, sys
root=Path(sys.argv[1]); d=A.openDocument(str(root/'MicroDuck-MaixCAM-Pro-Rear.FCStd'))
for o in d.Objects:
 if ('power_support' in o.Label or '电池' in o.Label or o.Name in ('RearPack','Robot','Trunk','ExtensionPCB')):
  try: print(o.Name, o.Label, o.TypeId, o.Placement, o.Mesh.isSolid() if hasattr(o,'Mesh') else '')
  except Exception: print(o.Name, o.Label)
mesh=Mesh.Mesh(str(root/'robot-parts'/'010-power_support.stl')); print('solid mesh',mesh.isSolid(),flush=True)
s=Part.Shape();s.makeShapeFromMesh(mesh.Topology,.02); print('converted',s.ShapeType,len(s.Shells),flush=True)
for shell in s.Shells:
 solid=Part.makeSolid(shell);print('valid',solid.isValid(),solid.Volume,flush=True)
