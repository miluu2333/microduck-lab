from build import *
from itertools import combinations
pieces={}
for name,file,col,g in json.loads((here/'03-Visual/parts.json').read_text()):
 if name=='Face':file='02-CAD/01-Face.stl'
 if name=='Carrier':file='02-CAD/02-Carrier.stl'
 m=tm.load(here/file)
 if not m.is_volume:print('check',name,m.is_volume);m.fix_normals()
 pieces[name]=M(m)
def common(a,b):
 if np.any(np.array(a.bounding_box()[0:3])>=b.bounding_box()[3:]) or np.any(np.array(b.bounding_box()[0:3])>=a.bounding_box()[3:]):return 0
 return (a^b).volume()
def hits(m,ex=()):
 return {k:round(u,5) for k,v in pieces.items() if k not in ex and (u:=common(m,v))>1.e-4}
bad={}
for i,j in combinations(pieces,2):
 v=common(pieces[i],pieces[j])
 if v>1e-4:bad[i+' / '+j]=round(v,6)
print('overlap',bad)
def cone(x,y,z,w,h,ap):
 return md.Manifold.batch_hull([box((x+d,y-ap-d*tan(radians(w/2)),z-ap-d*tan(radians(h/2))),(x+d+.002,y+ap+d*tan(radians(w/2)),z+ap+d*tan(radians(h/2)))) for d in (0,55)])
results={'parts':len(pieces),'pairs':len(list(combinations(pieces,2))),'overlaps':bad,'frusta':{},'plug':{},'screw_pass':{}}
for key,v in [('GC4653',(27.85,-14,5,81,51,5.5)),('RX',(24.66,10,10.7,70,60,1.6)),('TX',(22.31,10,19.8,70,60,1.8))]:
 results['frusta'][key]=hits(cone(*v))
print('optics',results['frusta'])
for span in [32,33,33.5,33.65,34,35,36,36.254,36.5,37]:
 z=20.45-span
 a=box((-19,1.6,z-3.4),(15.6,18.4,z+3.4))
 results['plug'][str(span)]=hits(a,['PMOD_socket'])
print('plug',results['plug'])
for name,y,z in [('gc',-14,5),('tof',10,20.45)]:
 ok=[]
 for p in np.arange(12,24,.1):
  if all(common(cyl(0,y+k*p,z,1.10,19),pieces['Carrier'])<1e-6 for k in [-.5,.5]):ok.append(round(p,1))
 results['screw_pass'][name]=[min(ok),max(ok)]
print('slots',results['screw_pass'])
alt=M(tm.load(cad/'03-RGB-Keeper.stl'))
skip=['Pin4','Pin5','Hex4','Hex5','Nut4','Nut5','Shim4','Shim5']
results['keeper']=hits(alt,skip)
for y in (-24.75,-3.25):
 results['keeper_'+str(y)]=hits(cyl(9.7,y,5,1.05,12),skip+['RGB_PCB'])
print('alt',results['keeper'],results['keeper_-24.75'],results['keeper_-3.25'])

(here/'check.json').write_text(json.dumps(results,indent=2))


