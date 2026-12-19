from pathlib import Path
import sys,os,json
sys.path.insert(0,os.path.join(os.environ['TEMP'],'duck_head_lib'))
sys.path.append(str(Path(__file__).resolve().parents[4]/'14_深度视觉建图/.venv/Lib/site-packages'))
import numpy as np,trimesh as tm
from zipfile import ZipFile
from lxml import etree as E
from PIL import Image, ImageDraw
here=Path(__file__).resolve().parent
ref=here.parents[1]/'背部装配-FreeCAD'
def meshes():
 data=json.loads((ref/'robot-parts.json').read_text(encoding='utf8'))
 with ZipFile(next((here.parents[3]/'05_打印件').glob('*.3mf'))) as z:
  for i,name in [(8,'face_part'),(21,'top_head_shell'),(2,'bottom_head_shell'),(3,'jaw')]:
   r=E.fromstring(z.read('3D/Objects/object_%d.model'%i))
   v=np.array([[c.get(k) for k in 'xyz'] for c in r.findall('.//{*}vertex')],float)
   f=np.array([[c.get(k) for k in ('v1','v2','v3')] for c in r.findall('.//{*}triangle')],int)
   obj=tm.Trimesh(v,f)
   info=next(a for a in data if a['mesh']==name)
   target=tm.load(ref/'robot-parts'/info['file'])
   yield name,obj,target
def draw(m,file):
 img=Image.new('RGB',(1320,840),'#dae3ee')
 p=ImageDraw.Draw(img)
 for j,(axis,y,sign) in enumerate([(0,2,1),(0,2,-1),(1,2,-1),(2,0,1)]):
  x=3-axis-y
  v=m.vertices-m.bounds.mean(0)
  s=min(620/m.extents[x],392/m.extents[y])
  u=np.c_[v[:,x]*s*sign+330+(j%2)*660,-v[:,y]*s+210+(j//2)*420]
  light=np.zeros(3);light[axis]=sign*.72;light[y]=.46;light[x]=-.46
  gray=np.clip(100+m.face_normals@light*125,40,250)
  for k in (m.triangles_center[:,axis]*sign).argsort():
   pts=[tuple(a) for a in u[m.faces[k]]]
   val=int(gray[k]);p.polygon(pts,fill=(int(val*.75),int(val*.9),val))
 img.save(file)
if __name__=='__main__':
 for name,m,t in meshes():
  print(name,m.extents,m.volume,t.volume,m.is_volume,t.is_volume,len(m.faces),len(t.faces))
  if name in ('face_part','top_head_shell'):draw(m,name+'.png')

