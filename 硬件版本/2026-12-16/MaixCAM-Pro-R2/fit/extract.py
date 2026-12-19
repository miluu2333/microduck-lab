"""先从归档读取板框和封装，再加载当前 JSON 覆盖位置。只写本目录。"""
import os,sys,json,csv,hashlib,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ME=ROOT.parents[1]/"2026-12-15/EasyDuck-review/ME"
OLD=ME.parent.parent/"EZDuck-NDP/PCB-layout"
os.chdir(OLD)
sys.path.insert(0,str(ROOT/'packing'))
sys.path.insert(0,str(ME))
from search import g,orig,a,u,sh
from stack import height
os.chdir(HERE)
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf-8")
def h(r):return 0.0 if r in ("J3","J4","J5") else height(r)
def emit(p):
 data=read(p)
 parts=data
 if 'result'in parts:parts=parts['result']
 if 'components'in parts:parts={k['designator']:k for k in parts['components']}
 for r,m in parts.items():
  if r not in g.a:continue
  pos=[m['x']*u,m['y']*u,m['rotation'],m['layer']]if isinstance(m,dict) else m
  g.put(r,*pos)
 if p.name=='stage0.json': g.put('R8',22.21,25.7,0,2)
 assert len(g.gg)==92
 print('legacy warnings',g.issues(False))
 stack=read(ME/'step_bounds.json')
 out={}
 for r,q in g.gg.items():
  m,n,ang,l=g.loc[r];b=q.bounds
  moved=r not in orig or any(abs(v-z)>.001 for v,z in zip(orig[r],g.loc[r]))
  x,y,w,k=q.bounds
  z,name=max([(1.20015,"PCB")]+[(j,t)for t,(p0,p1,_,p2,p3,j)in stack.items() if min(w,p2)>max(x,p0) and min(k,p3)>max(y,p1)])
  Z=h(r)
  if r in ('R27','L1','C2','U6','C10','C11','J6','C14','C24','RP1','C34','L3','J4'):
   print(r,round(Z,3),[round(v,3)for v in b],name,round(z,3),round(13.3-z-Z,3),round(23.96215-z-Z,3))
  out[r]=dict(pos=[m,n,ang,l],bbox=b,h=Z,moved=moved,model=g.a[r]["manufacturerId"] if r not in ('J3','J4','J5')else '2512焊线端',
    pads={p['padNumber']:s.bounds for p,s in zip(g.a[r]['pads'],g.pads[r])},through=g.th(r))
 write('parts.json',dict(source=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),parts=out))
if __name__=='__main__':emit(Path(sys.argv[1]).resolve()if len(sys.argv)>1 else ROOT/'build/stage0.json')

