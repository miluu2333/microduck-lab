"""Independent 3 mm OD, 18 mm straight sample applied to each pad. No actual cable model assumed."""
from extract import *
from shapely.geometry import box
from collections import defaultdict
from itertools import combinations
sys.path.insert(0,str(ME/'deps'))
import trimesh
cad=Path("D:/资料/MicroDuck/06_MaixCAM/hardware/背部装配-FreeCAD/robot-parts")
pack=read('parts.json')
parts=pack['parts']
plates=read('native-pads.json')
r=1.5;length=18.;lift=2.
def metric(t):
 return round(float(t),5)
def main():
 occupied={"spacer"+str(j):sh.Point(x,y).buffer(2.50)for j,(x,y)in enumerate([(3.0732,2.5103),(3.0732,43.5844),(59.5514,2.5103),(59.5514,43.5844)])}
 occupied["fan"]=box(23.9469,5.9715,38.9469,20.9715)
 for k,m in parts.items():
  if m['pos'][3]==1:occupied[k]=box(*m["bbox"])
  elif m["through"]:
   for n,b in m["pads"].items():occupied[k+"."+n]=box(*b)
 shell={f.name:trimesh.load_mesh(f).bounds.tolist()for f in (ME/'FT-carrier-world.stl',ME/'left-shell.stl',cad/'002-right_shell.stl',cad/'004-banana_pcb_locker.stl',cad/'012-np_f970.stl')}
 out={"diameter":2*r,"lift":lift,"length":length,"static":shell,"wires":{}}
 traces={}
 for t in ('J3','J4','J5'):
  obstacles={n:o for n,o in occupied.items()if n!=t}
  sign=1 if t=='J4'else -1
  for n,d in plates[t].items():
   name=t+"."+n
   x,y=d['center'];w,h=d['size']
   lo,hi=sorted([x,x+sign*length]);wire=box(lo,y-r,hi,y+r)
   traces[name]=wire
   land=box(*parts[t]["pads"][n])
   closest=sorted((metric(o.distance(wire)),k)for k,o in obstacles.items())
   clearance=sorted((metric(o.distance(land)),k)for k,o in obstacles.items())
   assert closest[0][0]>.25 and clearance[0][0]>.25
   solid_x=(-69.10+lift-r,-69.10+lift+r)
   out["wires"][name]=dict(center=[x,y],toward=sign,pad_to_obstacle=clearance[:5],
      outline_to_obstacle=sorted((metric(o.distance(occupied[t])),k)for k,o in obstacles.items())[:3],
      straight_projection=wire.bounds,wire_obstacle=closest[:5],
      world=[solid_x[0],23.048947-y-r,96+lo,solid_x[1],23.048947-y+r,96+hi],
      projected_shell_gap={k:metric(bounds[0][0]-solid_x[1])for k,bounds in shell.items()},
      same_jacket_pair_gap=metric(abs(plates[t]['1']['center'][1]-plates[t]['2']['center'][1])-2*r),
      board_edge_exit=metric((62.624597-x)if sign>0 else x),
      board_thickness_separation=metric(lift-r+1.6))
   print(name,"land",clearance[:2],"wire",closest[:3])
 out["minimum_wire_separation"]=min(metric(a.distance(b))for a,b in combinations(traces.values(),2))
 out["corner_clearance"]={r:min(metric(occupied[r].distance(shape))for k,shape in occupied.items()if k.startswith('spacer'))for r in ("J4","J3","J5","C34","C37")}
 out["fan_fasteners"]=[]
 for x in (25.4469,37.4469):
  for y in (7.4715,19.4715):
   for side in (1,2):
    dist,ref=min((box(*a['bbox']).distance(sh.Point(x,y)),k)for k,a in parts.items()if a['pos'][3]==side)
    out["fan_fasteners"].append(dict(hole=[x,y],layer=side,closest=ref,center_distance=metric(dist),example_3p5mm_head_gap=metric(dist-1.75)))
 write("wires.json",out)
if __name__=='__main__':main()

