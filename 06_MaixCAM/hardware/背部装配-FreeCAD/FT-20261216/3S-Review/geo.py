from pathlib import Path
import sys,os,json,itertools
sys.path.insert(0,os.path.join(os.environ['TEMP'],'duck_head_lib'))
here=Path(__file__).resolve().parent
root=here.parents[4]
sys.path.append(str(root/'14_深度视觉建图/.venv/Lib/site-packages'))
import numpy as np,trimesh as tm,manifold3d as md
from zipfile import ZipFile
from lxml import etree as E
from scipy.spatial import cKDTree
ref=here.parents[1]
data=json.loads((ref/'robot-parts.json').read_text(encoding='utf8'))
def old(i):return tm.load(ref/'robot-parts'/data[i]['file'])
def raw(i):
 with ZipFile(next((root/'05_打印件').glob('*.3mf'))) as z:
  r=E.fromstring(z.read('3D/Objects/object_%d.model'%i))
  v=np.array([[c.get(k) for k in 'xyz'] for c in r.findall('.//{*}vertex')],float)
  f=np.array([[c.get(k) for k in ('v1','v2','v3')] for c in r.findall('.//{*}triangle')],int)
  return tm.Trimesh(v,f)
def M(s):
 m=md.Manifold(md.Mesh(np.array(s.vertices,dtype='float32'),np.array(s.faces,dtype='uint32')))
 assert m.status()==md.Error.NoError,m.status()
 return m
def T(m):
 a=m.to_mesh()
 return tm.Trimesh(a.vert_properties[:,:3],a.tri_verts)
def box(a,b):return md.Manifold.cube(tuple(np.array(b)-a)).translate(a)
def carrier():
 m=tm.load('../FT-carrier.stl')
 m.apply_translation([-54.1,-27.25,75.93236541748]-m.bounds[0])
 return m
def align(i,j):
 m=raw(i);t=old(j)
 k=cKDTree(t.vertices)
 results=[]
 for row in itertools.permutations(range(3)):
  for signs in itertools.product([-1,1],repeat=3):
   R=np.eye(3)[list(row)]*np.array(signs)[:,None]
   if np.linalg.det(R)<0 or np.max(abs(abs(R)@m.extents-t.extents))>6:continue
   pts=(m.vertices-m.bounds.mean(0))@R.T+t.bounds.mean(0)
   for _ in range(10):
    dd,idx=k.query(pts)
    pts+=np.median(t.vertices[idx]-pts,axis=0)
   dd=k.query(pts)[0]
   results.append((np.percentile(dd,45),R,pts,dd))
 err,R,pts,dd=min(results,key=lambda a:a[0])
 m.vertices=pts
 print(i,j,m.bounds.round(3).tolist(),np.percentile(dd,[25,50,95,100]).round(4),m.is_volume)
 return m
if __name__=='__main__':
 a=M(carrier())
 for i,j in [(26,8),(37,1),(13,2),(23,5)]:
  m=align(i,j);m.export(str(i)+'b.stl')
  print('in, out', (M(m)^a).volume(),(M(m)-a).volume())
 for i in [2,6]:
  m=old(i);print(i,m.bounds.round(3).tolist(),m.is_volume)

