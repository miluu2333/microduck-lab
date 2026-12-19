import UnityPy,sys, numpy as np
from pathlib import Path
from UnityPy.helpers.MeshHelper import MeshHandler
r=Path(sys.argv[1]); en=UnityPy.load(*(str(r/s) for s in ['level0','sharedassets0.assets','resources.assets','globalgamemanagers.assets']))
for obj in en.objects:
 if obj.type.name=='Mesh' and obj.path_id in range(33,52):
  d=obj.read(); helper=MeshHandler(d);helper.process(); v=np.asarray(helper.m_Vertices);print(obj.path_id,d.m_Name,len(v), v.min(axis=0),v.max(axis=0),[len(s) for s in helper.get_triangles()]);print('    subsets',[(s.vertexCount,s.indexCount) for s in d.m_SubMeshes]); print('    colors',None if helper.m_Colors is None else np.unique(np.around(helper.m_Colors,3),axis=0)[:15])
 if obj.type.name=='LineRenderer':
  d=obj.read(); print('LINE',obj.path_id,d.m_GameObject.read().m_Name,len(d.m_Positions),d.m_UseWorldSpace,d.m_Positions[:5])
 if obj.type.name=='GameObject' and obj.path_id in (188,9):
  d=obj.read(); print('COMP',d.m_Name,[(p.component.deref().type.name,p.component.path_id) for p in d.m_Component]); print('CHILD',[(p.path_id,p.read().m_GameObject.read().m_Name) for p in d.m_Component[0].component.read().m_Children])
