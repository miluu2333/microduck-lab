"""Use direct STEP TopoDS import to avoid per-document overhead."""
from step_check import *
def fast(fn):
 version='60174'if '60174'in fn.name else '60173'
 model=Part.read(str(fn))
 s=model.Solids
 print("loaded",version,len(s),flush=True)
 anchor=json.loads((HERE.parent/'io'/'official-step-anchors.json').read_text('utf-8'))[fn.name]
 x0,y0,z0,x1,y1,z1=anchor['Board']
 shapes=[]
 for n,v in enumerate(s):
  a,b,c,x,y,z=bounds(v)
  if z<1.199 or x<x0 or y<y0 or a>x1 or b>y1:continue
  if max(abs(t)for t in (a,b,c,x,y,z))>200:continue
  offset=V(-x0,-y0,0)
  tag="PCB" if abs(a-x0)<.01 and abs(b-y0)<.01 and abs(x-x1)<.01 else f"s{n}"
  if abs(z-anchor['H2']['box'][5])<.01 and x-x0<18:tag="H2:"+tag
  shapes.append((tag,v,(a-x0,b-y0,c,x-x0,y-y0,z)))
 out=dict(source=str(fn),sha256=hashlib.sha256(fn.read_bytes()).hexdigest(),parts_source=pack['sha256'],objects=[(name,b)for name,_,b in shapes],screen={})
 print("selected",len(shapes),max((b[-1],name)for name,v,b in shapes),flush=True)
 for r,a in p.items():
  if a['pos'][3]!=2:continue
  x,y,u,v=a['bbox'];h=a['h']
  local=[(tag,s,b)for tag,s,b in shapes if min(u,b[3])>max(x,b[0]) and min(v,b[4])>max(y,b[1])]
  obstacle=max(local,key=lambda t:t[2][5])
  row={'max_z':round(obstacle[2][5],5),'blocker':obstacle[0]}
  for suffix,plane in (("direct",13.30),("spacers",23.96215)):
   env=footprint(r,plane);env.translate(V(x0,y0,0))
   zs=plane-h
   critical=[(tag,s,b)for tag,s,b in local if b[5]>zs+.00001]
   intersections=[]
   if r not in ('J1','J2'):
    for tag,s,b in critical:
     vol=abs(s.common(env).Volume)
     if vol>.0001:intersections.append((tag,round(vol,5)))
   row[suffix]=dict(budget=round(zs-obstacle[2][5],5),common_mm3=intersections)
  if r in ("C14","C24","L1","R27","RP1","C2","J6","J7"):print(version,r,row,flush=True)
  out['screen'][r]=row
 (HERE/("solid_"+version+".json")).write_text(json.dumps(out,indent=1),encoding="utf-8")
if __name__=='__main__':
 car()
 for f in reversed(sorted((HERE.parent/'io').glob('*6017*.step'))):fast(f)

