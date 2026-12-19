import FreeCAD as A,Part,MeshPart,json,sys
from pathlib import Path
V=A.Vector
out=Path("CAD").resolve()
out.mkdir(exist_ok=True)
def rect(x0,x1,y,z0,z1,r=0,axis=0):
 s=Part.makeBox(x1-x0,2*y,z1-z0,V(x0,-y,z0))
 if r:s=s.makeFillet(r,[e for e in s.Edges if abs(e.tangentAt(0)[axis])>.99])
 return s
def save(m,name):
 assert m.isValid() and len(m.Solids)==1,(name,m.isValid(),len(m.Solids))
 print(name,m.Volume,m.BoundBox,flush=True)
 m.exportStep(str(out/(name+".step")))
 MeshPart.meshFromShape(Shape=m,LinearDeflection=.028,AngularDeflection=.13,Relative=False).write(str(out/(name+".stl")))
def make():
 a=Part.read(str(Path("../FT-carrier.step").resolve()))
 # Remove the original latch tip. Keep original trunk-side surface.
 a=a.cut(rect(-32,-23.4,6.0,75,81.2))
 # Open lower shoulders for the webbing. Preserve hole lands.
 a=a.cut(rect(-55,-49,17.18,93,104))
 print("base",len(a.Solids),a.isValid(),flush=True)
 # Clearance to the original transverse latch and left-shell corner
 a=a.cut(rect(-32,-30.5,22.15,151.25,159))
 a=a.cut(Part.makeBox(2.4,2.5,1.05,V(-31.25,24.15,157.30)))
 # tilted pack coordinates measured from the top inside edge
 def pose(s):
  s.rotate(V(),V(0,1,0),16);s.translate(V(-28.3,0,145.4));return s
 q=rect(1,3.7,14.6,-81,3.35,1.25)
 q=q.fuse(rect(-17,3.7,14.6,-81,-78,2.0,2)).fuse(rect(-8,3.7,14.6,1.0,3.35,1.8,2))
 for lo,hi in [(-73,-59),(-40,-26),(-6.5,-2.5)]:
  q=q.cut(rect(0,5,8.5,lo,hi,1.8))
 q=pose(q)
 for y in [-14.6,12.1]:
  points=[(-22.75,84.5),(-42.9,84.5),(-26.6,141.2),(-22.75,141.2)]
  pts=[V(x,y,z) for x,z in points+[points[0]]]
  q=q.fuse(Part.Face(Part.makePolygon(pts)).extrude(V(0,2.5,0)))
 # cut belt passages across supporting ribs
 for h in [-50,-16]:
  q=q.cut(pose(rect(3.5,6.05,16,h-5.9,h+5.9)))
 q=q.removeSplitter()
 print('deck',q.isValid(),len(q.Solids),q.BoundBox,flush=True)
 a=a.fuse(q).removeSplitter()
 save(a,'FT-3S')
if __name__=="__main__":make()

