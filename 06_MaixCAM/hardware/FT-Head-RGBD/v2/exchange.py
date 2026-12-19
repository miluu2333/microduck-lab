import FreeCAD as A,Part
from pathlib import Path
out=Path('02-CAD').resolve()
doc=A.openDocument(str(out/'FT-Head-v2.Full.FCStd'))
obs=[o for o in doc.Objects if hasattr(o,'Shape')]
print(len(obs))
assert all(o.Shape.isValid() for o in obs)
Part.export(obs,str(out/'RGBD-Stack-v2.step'))
s=Part.read(str(out/'RGBD-Stack-v2.step'))
print('solids',len(s.Solids),'valid',s.isValid(), 'parts',len(obs))
