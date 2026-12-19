from extract import *
sys.path.append(str(here.parents[2]/'14_深度视觉建图/.venv/Lib/site-packages'))
from scipy.spatial import cKDTree
import itertools
def align():
 for name,m,t in meshes():
  k=cKDTree(t.vertices)
  results=[]
  for row in itertools.permutations(range(3)):
   for signs in itertools.product([-1,1],repeat=3):
    R=np.eye(3)[list(row)]*np.array(signs)[:,None]
    if np.linalg.det(R)<0 or np.max(abs(abs(R)@m.extents-t.extents))>1:continue
    pts=m.vertices@R.T+t.bounds.mean(0)
    dd=k.query(pts)[0]
    results.append((np.percentile(dd,65),R,pts,dd))
  err,R,pts,dd=min(results,key=lambda a:a[0])
  print(name,R.tolist(),np.percentile(dd,[50,65,95,100]).round(4))
  m.vertices=pts-[64.297389,-.091378,248.098647]
  print(m.bounds.round(3))
  m.export(name+'.stl')
  if name=='face_part':
   for f in sorted(m.facets,key=lambda f:-m.area_faces[f].sum())[:10]:
    vs=m.triangles[f].reshape(-1,3)
    print(vs.min(0).round(2),vs.max(0).round(2),round(m.area_faces[f].sum(),2))
if __name__=='__main__':align()

