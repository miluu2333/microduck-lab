import itertools,json,sys,pathlib,math
root=pathlib.Path(sys.argv[1]); d=json.loads((root/sys.argv[2]).read_text(encoding='utf-8-sig')); parts=d['components']; holes=json.loads((root/'machining-reference.json').read_text())['holes_mm'];
def bb(p): return [p['bbox'][k]*.0254 for k in ('minX','minY','maxX','maxY')]
for p in parts:
 if p['designator'].startswith('J') or p['designator']=='C2': print(p['designator'],p['layer'],['%.1f'%v for v in bb(p)],[(a['padNumber'],a['net'],round(a['x']*.0254,1),round(a['y']*.0254,1)) for a in p['pads'] if a['layer']==12]);
 for h in holes:
  l,b,r,t=bb(p); dx=max(l-h['x'],h['x']-r,0);dy=max(b-h['y'],h['y']-t,0)
  if math.hypot(dx,dy)<3.0: print('HOLE proximity',p['designator'],h['x'],h['y'],round(math.hypot(dx,dy),2))
for p,q in itertools.combinations(parts,2):
 if p['layer']!=q['layer']:continue
 l,b,r,t=bb(p); L,B,R,T=bb(q); x=min(r,R)-max(l,L);y=min(t,T)-max(b,B)
 if x>0 and y>0: print('OVERLAP',p['designator'],q['designator'],round(x,2),round(y,2))
print('copper',d.get('copper'),d.get('routedLines'))

