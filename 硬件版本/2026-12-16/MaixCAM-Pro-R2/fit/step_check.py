"""在独立 FreeCAD Python 解释器中只读载入 Sipeed STEP，按板框左下角配准。"""
from pathlib import Path
import FreeCAD as A, Part, Import, math, json, hashlib,sys
HERE=Path(__file__).resolve().parent
M=HERE.parents[2]/"2026-12-15/EasyDuck-review/ME"
V=A.Vector
pack=json.loads((HERE/"parts.json").read_text("utf-8"))
p=pack['parts']
def box(x,y,z,X,Y,Z):
 return Part.makeBox(X-x,Y-y,Z-z,V(x,y,z))
def bounds(s):return tuple(getattr(s.BoundBox,k)for k in ('XMin','YMin','ZMin','XMax','YMax','ZMax'))
def footprint(r,base,body=True):
 a=p[r];x,y,u,v=a["bbox"];h=a['h'];z=base-h
 if r in ("C14","C24","C34","C2","C17","C27","C37") and body:
  return Part.makeCylinder(5 if r in ("C14","C24","C34")else 3.15,h,V((x+u)/2,(y+v)/2,z))
 return box(x,y,z,u,v,base)
def car():
 # 顶层沿世界 +X。全体刚性元件先按 Z 向最靠近板的承台面作保守边界，另对焊线试样进行实体校验。
 carrier=Part.Shape();carrier.read(str(M/"carrier.brp"))
 print("carrier",bounds(carrier),flush=True)
 out={"carrier":bounds(carrier),"clearance":{},"wires":{}}
 for r,a in p.items():
  if a['pos'][3]!=1:continue
  x,y,u,v=a["bbox"]
  if a['h']>0:
   out["clearance"][r]=round(carrier.BoundBox.XMin+69.1-a['h'],5)
 for r in ("J3","J4","J5"):
  sign=1 if r=="J4" else -1
  for num,pad in p[r]["pads"].items():
   x,y,U,Vv=pad;px=(x+U)/2;py=(y+Vv)/2
   # 3.0 mm OD example. Wire center 2.0 mm off surface, straight 18 mm.
   wire=Part.makeCylinder(1.5,18,V(-67.10,23.048947-py,96+px),V(0,0,sign))
   out["wires"][r+"."+num]=dict(world_bbox=bounds(wire),carrier_clearance_X=round(carrier.BoundBox.XMin-wire.BoundBox.XMax,4))
 (HERE/'carrier.json').write_text(json.dumps(out,indent=1),encoding="utf-8")

if __name__=='__main__':car()

