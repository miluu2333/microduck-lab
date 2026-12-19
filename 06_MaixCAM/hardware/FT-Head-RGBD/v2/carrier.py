"""Run using FreeCAD's Python. X is forward, Y towards viewer right, Z up. mm."""
from pathlib import Path
import FreeCAD as A,Part,MeshPart
V=A.Vector
here=Path(__file__).resolve().parent
out=here/'02-CAD';out.mkdir(exist_ok=True)
def poly(x,pts,t):
    w=[V(x,y,z) for y,z in pts]
    return Part.Face(Part.makePolygon(w+[w[0]])).extrude(V(t,0,0))
def cyl(x,y,z,r,h):return Part.makeCylinder(r,h,V(x,y,z),V(1,0,0))
def window(y,z,w,h,r):
    a=Part.makeBox(32,w,h,V(-8,y-w/2,z-h/2))
    return a.makeFillet(r,[e for e in a.Edges if e.BoundBox.XLength>31])
def save(s,n):
    s=s.removeSplitter()
    assert len(s.Solids)==1 and s.isValid()
    s.exportStep(str(out/(n+'.step')))
    MeshPart.meshFromShape(Shape=s,LinearDeflection=.025,AngularDeflection=.14,Relative=False).write(str(out/(n+'.stl')))
    print(n,round(s.Volume,2))
def cutouts(a):
    # Axis distances 20.3 (RGB) and 16.3 (range). Elongated clearance holes.
    for y,z,w,h in [(-24.15,5,4.45,2.55),(-3.85,5,4.45,2.55),(1.85,20.45,4.65,2.90),(18.15,20.45,4.65,2.90)]:
        a=a.cut(window(y,z,w,h,1.16))
    # Back of imager, central flex and connector clearance.
    a=a.cut(window(-14,5,13.4,15.8,1.25))
    a=a.cut(window(-14,-5,19.0,14.4,1.4))
    # PMOD 2x6 at lower edge, plus clear backing for components.
    a=a.cut(window(10,-16,21.4,18.6,1.6))
    a=a.cut(window(10,5.1,15.8,18.0,2))
    for y in [-1.25,22.8]:
        a=a.cut(window(y,-3.4,1.6,4,.6))
    return a
def make():
    outline=[(-33.5,-8),(-25,-15.6),(-2,-15.6),(22,-15.6),(33.5,-8),(33.5,8),(25,15.6),(22.1,20.6),(20.3,23.45),(-4.7,23.45),(-23,16),(-33.5,8)]
    s=poly(12.6,outline,2.2)
    for y in (-30,30):
        for z in (-4.5,4.5):
            s=s.fuse(cyl(0,y,z,2.65,12.8))
            s=s.cut(cyl(-1,y,z,1.2,18))
    s=cutouts(s)
    save(s,'02-Carrier')
    g=poly(0,[(-28,-15.6),(25,-15.6),(25,23.45),(-28,23.45)],1.2)
    g=cutouts(g)
    save(g,'00-Gauge')
if __name__=='__main__':make()
