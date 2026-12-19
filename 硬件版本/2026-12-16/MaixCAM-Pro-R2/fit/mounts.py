"""Tolerancing worksheet. All allowances below are screening choices, not measurements."""
from extract import *
from shapely.geometry import box, Point
from zipfile import ZipFile
native=read("parts.json")["parts"]
p=read("native-pads.json")
boards={v:read(f"solid_{v}.json")["objects"]for v in ('60174','60173')}
a=json.loads((ROOT/"build/placed.json").read_bytes())
def contours(obj):
 b=obj['bbox']
 return (round((b['minX']+b['maxX'])*.0254/2,5),round((b['minY']+b['maxY'])*.0254/2,5), round((b['maxX']-b['minX']-obj['lineWidth'])*.0254,5))
fills=sorted(contours(o) for o in a['copper']['fills'])
x,y,d=max(fills,key=lambda c:c[2])
fan=box(x-7.5,y-7.5,x+7.5,y+7.5)
shim=box(x-6.1,y-6.1,x+6.1,y+6.1).buffer(1.4,quad_segs=256)
screws=[(l,t)for l,t,diam in fills if abs(diam-1.7)<.01]
corners=[(l,t)for l,t,diam in fills if abs(diam-3)<.01]
assert len(screws)==4 and len(corners)==4
bodies={k:box(*v["bbox"])for k,v in native.items()}
def maxshape(r,w,h):
 t,q,*_=native[r]["pos"]
 return box(t-w/2,q-h/2,t+w/2,q+h/2)
# C11 uses the full library outline for screening. Conditional 1210 nominal outline is solely an aid.
true={'R28':maxshape('R28',6.6,3.4),'C11':maxshape('C11',3.2,2.5),
      'C17':Point(*native['C17']['pos'][:2]).buffer(3.15,quad_segs=256)}
def fmt(x):return round(float(x),4)
def direct(xy,r):
 o=Point(*xy)
 return {"ref":r,"hole":xy,"to_frame":fmt(o.distance(bodies[r])),
         "to_case":fmt(o.distance(true[r]))if r in true else None,
         "to_copper":fmt(min(o.distance(box(*v))for v in native[r]["pads"].values())),
         "full_fan_2D_to_frame":fmt(fan.distance(bodies[r])),
         "full_fan_2D_to_case":fmt(fan.distance(true[r]))if r in true else None,
         "shim_2D_to_case":fmt(shim.distance(true[r]))if r in true else None,
         "full_fan_2D_to_copper":fmt(min(fan.distance(box(*v))for v in native[r]["pads"].values()))}
def axis_envelope(xy,side):
 c=Point(*xy)
 q=[(c.distance(bodies[r]),r)for r,v in native.items()if v["pos"][3]==side]
 pads=[(c.distance(box(*z)),r+'.'+n)for r,v in native.items()if v["pos"][3]==side or v['through']for n,z in v["pads"].items()]
 q0,r0=min(q);q1,r1=min(pads)
 row={"center":xy,"side":side,"nearest":r0,"dist":fmt(q0),"pad":r1,"dist_pad":fmt(q1),
      "residual_after_D2p6_e0p2":fmt(q0-1.3-.20),"copper_after_D2p6_e0p2":fmt(q1-1.3-.20)}
 if side==2:
  for k,m in boards.items():
   z=max(z1 for n,(a,b,z0,u,v,z1)in m if c.distance(box(a,b,u,v))<=1.5)
   row["z_gap_22_"+k]=fmt(23.96215-z-1.6)
 return row
def column(xy,side):
 c=Point(*xy)
 q=[(c.distance(bodies[r]),r)for r,v in native.items()if v["pos"][3]==side]
 pads=[(c.distance(box(*z)),r+'.'+n)for r,v in native.items()if v["pos"][3]==side or v['through']for n,z in v['pads'].items()]
 m,k=min(q);u,h=min(pads)
 return {"corner":xy,"side":side,"ref":k,"D5_to_frame":fmt(m-2.5),"pad":h,"D5_to_copper":fmt(u-2.5)}
out={"panel":fills,"fan_xy":[x,y],"hole_clearances":[axis_envelope(xy,s)for xy in screws for s in (1,2)],
     "column_clearances":[column(xy,s)for xy in corners for s in (1,2)],
     "local":[direct(min(screws,key=lambda xy:bodies[r].distance(Point(*xy))),r)for r in ("C17","C11","R28","C10","C14","C24","R25","RP2")],
     "post_clearance":{}}
for m in (1.4,1.6):
 out["post_clearance"]["M"+str(m)]={"board_nom":fmt((1.7-m)/2),"board_condition":fmt((1.65-m)/2-.08),"shim_fan_nom":fmt((1.90-m)/2),"shim_fan_condition":fmt((1.85-m)/2-.15)}
actual=sh.Polygon([(a*u,b*u)for a,b in a['outline']['points']])
assert actual.equals(g.board)
out["corner_support"]=[]
for q in corners:
 t=Point(*q);ring=t.buffer(2.5,quad_segs=256).difference(t.buffer(1.55,quad_segs=256))
 area=ring.difference(actual).area
 out["corner_support"].append(dict(center=q,dist_to_edge=fmt(t.distance(actual.boundary)),ring_offboard_mm2=fmt(area),ring_on_board_fraction=fmt(1-area/ring.area),remaining_ligament=fmt(t.distance(actual.boundary)-1.5)))
out["conditional_tolerance"]={"C17_full_fan_min":fmt(out["local"][0]["full_fan_2D_to_case"]-.15-.15-.15-.10*math.sqrt(2)),"R28_full_fan_min":fmt(out["local"][2]["full_fan_2D_to_case"]-.15-.15-.10),"R28_copper_fan":fmt(out["local"][2]["full_fan_2D_to_copper"]-.15-.10-.10)}
write("mount-dimensions.json",out)
for z in out['local'][:3]+out['hole_clearances']+out["column_clearances"]:print(z)

