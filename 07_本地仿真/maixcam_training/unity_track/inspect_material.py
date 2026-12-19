import UnityPy,sys
from pathlib import Path
r=Path(sys.argv[1]); en=UnityPy.load(*(str(r/s) for s in ['level0','sharedassets0.assets','resources.assets','globalgamemanagers.assets']))
for obj in en.objects:
 if obj.type.name=='Material' and obj.peek_name() in ('Track','Ground','Track_Border'):
  d=obj.read();print(d.m_Name,d.m_SavedProperties.m_Colors,d.m_SavedProperties.m_TexEnvs)
