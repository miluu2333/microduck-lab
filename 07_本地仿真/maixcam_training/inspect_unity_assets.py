import UnityPy,sys,collections
from pathlib import Path
r=Path(sys.argv[1]); en=UnityPy.load(*(str(r/s) for s in ['level0','sharedassets0.assets','resources.assets','globalgamemanagers.assets']))
print(collections.Counter((o.assets_file.name,o.type.name) for o in en.objects)); print('NAME INSPECT')
for o in en.objects:
 if o.type.name in ('GameObject','Mesh','Material','Texture2D'):
  t=o.peek_name()
  if t: print(o.assets_file.name,o.path_id,o.type.name,t)
