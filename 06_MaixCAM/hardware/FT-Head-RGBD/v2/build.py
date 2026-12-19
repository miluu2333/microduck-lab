from extract import *
import manifold3d as md
from math import sin,cos,radians,tan
cad=here/'02-CAD'
out=here/'01-Print';out.mkdir(exist_ok=True)
def M(s):
    m=md.Manifold(md.Mesh(np.array(s.vertices,dtype='float32'),np.array(s.faces,dtype='uint32')))
    assert m.status()==md.Error.NoError
    return m
def T(m):
    assert m.status()==md.Error.NoError
    a=m.to_mesh()
    return tm.Trimesh(a.vert_properties[:,:3],a.tri_verts)
def box(a,b):
    return md.Manifold.cube(tuple(np.array(b)-a)).translate(a)
def cyl(x,y,z,r,h):
    return md.Manifold.cylinder(h,r,quality=64).rotate([0,90,0]).translate([x,y,z])
def slot(y,z,w,h,r=1):
    return md.Manifold.batch_hull([cyl(-3,y+sy*(w/2-r),z+sz*(h/2-r),r,5) for sy in (-1,1) for sz in (-1,1)])
def mod():
    m=tm.load(here/'face_part.stl')
    front=float(m.bounds[1,0])
    rear=float(m.vertices[np.abs(m.vertices[:,0]+1.3)<.001,0].min())
    a=M(m)
    # replace original lens aperture and accessory, with a continuous web.
    for y1,y2,z in [(-10,10,13.6),(9.8,35.25,6.7)]:
        a=a-box((-15,y1,-z),(1,y2,z))
    for y1,y2,z in [(-10.3,10.3,13.95),(9.4,35.48,7.1)]:
        a=a+box((rear,y1,-z),(front,y2,z))
    for y in [-30,30]:
        for z in [-4.5,4.5]:a=a-cyl(-3,y,z,1.2,5)
    a=a-slot(-14,-4,19.6,16,1.8)-slot(10,-16.5,21.6,20,1.25)
    return a
def printmesh(t,n):
    b=t.copy()
    b.vertices=np.column_stack((t.vertices[:,1],-t.vertices[:,2],-t.vertices[:,0]))
    b.apply_translation([-b.bounds.mean(0)[0],-b.bounds.mean(0)[1],-b.bounds[0,2]])
    p=out/(n+'.stl')
    b.export(p)
    a=tm.load(p)
    print(n, a.extents.round(4),a.volume,a.is_volume,a.body_count)
    assert a.is_volume and a.body_count==1
    return {'size':a.extents.round(3).tolist(),'volume_mm3':round(a.volume,1),'closed':bool(a.is_volume),'parts':int(a.body_count)}
def run():
    f=mod();fm=T(f)
    fm.export(cad/'01-Face.stl')
    stats={'01-Face':printmesh(fm,'01-Face')}
    for n in ['02-Carrier','00-Gauge']:
        stats[n]=printmesh(tm.load(cad/(n+'.stl')),n)
    (here/'print.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':run()
