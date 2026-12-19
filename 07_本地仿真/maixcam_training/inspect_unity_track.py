import UnityPy,sys
from pathlib import Path
r=Path(sys.argv[1]); en=UnityPy.load(*(str(r/s) for s in ['level0','sharedassets0.assets','resources.assets','globalgamemanagers.assets']))

def ptrname(p):
 return p.deref().peek_name() if p else None

def tree(tr, level=0):
 go=tr.m_GameObject.read();
 flags=[]
 for c in go.m_Component:
  p=c.component; ty=p.deref().type.name
  if ty in ('MeshFilter','MeshCollider','MeshRenderer','BoxCollider'):
   d=p.read()
   val=ptrname(d.m_Mesh) if hasattr(d,'m_Mesh') else ([ptrname(m) for m in d.m_Materials] if ty=='MeshRenderer' else (d.m_Center,d.m_Size,d.m_IsTrigger))
   flags.append((ty,val))
 v=tr.m_LocalPosition; s=tr.m_LocalScale; q=tr.m_LocalRotation
 print(' '*level,go.m_Name,go.m_IsActive,tuple(round(x,4) for x in (v.x,v.y,v.z)), tuple(round(x,4) for x in (s.x,s.y,s.z)),tuple(round(x,4) for x in (q.x,q.y,q.z,q.w)), flags)
 for p in tr.m_Children: tree(p.read(),level+1)
for o in en.objects:
 if o.type.name=='Transform':
  t=o.read()
  if o.assets_file.name=='level0' and not t.m_Father:
   go=t.m_GameObject.read()
   print('ROOT',go.m_Name,o.path_id)
   if go.m_Name in ('track','其它物件','路线','line') or '赛' in go.m_Name: tree(t)
