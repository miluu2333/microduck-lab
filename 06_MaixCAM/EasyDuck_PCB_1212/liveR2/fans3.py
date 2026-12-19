from put3 import *
import itertools
cx,cy=31.4469,13.4715
cuts=[(cx,cy,6.75)]+[(cx+x,cy+y,.85)for x in [-6,6]for y in [-6,6]]
polys=[P(x,y).buffer(r,quad_segs=40 if r>2 else 12)for x,y,r in cuts]
if __name__=='__main__':
 t=get('R3/beforeFan.epro2');assert len(t[pcb]['FILL'])==4 and len(t[pcb]['COMPONENT'])==89
 print('web',min(p.distance(q) for p,q in itertools.combinations(polys,2)), 'edge',min(p.distance(board.boundary) for p in polys),'copper',min((p.distance(z),k)for p in polys for k,v in pads.items()for z in v))
 assert all(board.contains(p) and p.distance(board.boundary)>1.9 and all(p.distance(z)>.6 for v in pads.values() for z in v) for p in polys)
 assert all(p.distance(q)>.8 for p,q in itertools.combinations(polys,2))
 book('fan_cut',[('pcb.fill.create',dict(points=[[round(x/u,4),round(y/u,4)] for x,y in p.exterior.coords],layer=12,fillMode='solid',lineWidth=.1,locked=False)) for p in polys]);print([(x['Text'],x['Mirror'],x['Rotation'],x['BBox'],x['X'],x['Y']) for x in json.load(open('R3/layout.json'))['silk']if x['Kind']=='string']);
