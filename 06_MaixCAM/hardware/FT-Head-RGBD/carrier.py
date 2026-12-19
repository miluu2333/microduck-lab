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
    a=Part.makeBox(18,w,h,V(-8,y-w/2,z-h/2))
    return a.makeFillet(r,[e for e in a.Edges if e.BoundBox.XLength>17])
def save(s,n):
    s=s.removeSplitter()
    assert len(s.Solids)==1 and s.isValid()
    s.exportStep(str(out/(n+'.step')))
    MeshPart.meshFromShape(Shape=s,LinearDeflection=.025,AngularDeflection=.14,Relative=False).write(str(out/(n+'.stl')))
    print(n,round(s.Volume,2))
def make():
    outline=[(-33.5,-8),(-26,-17.8),(26,-17.8),(33.5,-8),(33.5,8),(22,17.8),(-22,17.8),(-33.5,8)]
    # Flat mounting front, rear pillars for clearance and removable M2 interface.
    s=poly(3,outline,2)
    for y in (-30,30):
        for z in (-4.5,4.5):
            s=s.fuse(cyl(0,y,z,2.95,3.2))
            s=s.cut(cyl(-1,y,z,1.2,8))
    for y in [-26.45,0,26.45]:
        for z in [-4.9,6.5]:
            s=s.cut(window(y,z,1.8,4.3,.65))
    # Open through cut-outs at lower edge for the flex and PMOD harness.
    s=s.cut(window(-13.4,-16.4,19,10,1.0))
    s=s.cut(window(13.4,-14,21,13,1.0))
    save(s,'02-Carrier')
    # Printable test coupon with through-apertures for connector and FPC.
    g=poly(0,[(-26,-9),(26,-9),(26,9),(-26,9)],1.3)
    g=g.cut(window(-13.4,0,19,6,1)).cut(window(13.4,0,21,11,1))
    g=g.cut(cyl(-1,-1,0,1.2,4))
    save(g,'00-Gauge')
if __name__=='__main__':make()
