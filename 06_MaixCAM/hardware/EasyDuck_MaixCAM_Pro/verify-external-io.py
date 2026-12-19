import json,sys,itertools
p=json.load(open(sys.argv[1],encoding='utf-8-sig')); prior=json.load(open(sys.argv[2],encoding='utf-8-sig'))
new={c['designator']:c for c in p['components']}; old={c['designator']:c for c in prior['components']}; added=new.keys()-old.keys()
nets=lambda c:{a['padNumber']:a['net'] for a in c['pads']}
for i in range(1,13):
 pin=str(i); target=f'H3_PIN{i:02}'; assert nets(new['J2'])[pin]==nets(new['J10'])[pin]==target,(pin,target)
for k in ('J1','J2'):
 assert all(new[k][f]==old[k][f] for f in ('x','y','rotation','layer','locked'))
print('12 straight-through pad pairs, two locked original header positions and original outline:',p['outline']==prior['outline'])
for a,b in itertools.combinations(new.values(),2):
 if a['designator'] not in added and b['designator'] not in added: continue
 A,B=a['bbox'],b['bbox']; x=min(A['maxX'],B['maxX'])-max(A['minX'],B['minX']); y=min(A['maxY'],B['maxY'])-max(A['minY'],B['minY']);
 if min(x,y)>0: print('bbox overlap:',a['designator'],b['designator'],round(x*.0254,3),round(y*.0254,3))
for a in ('J10','J11','J12','J13','J14'):
 print(a, [round(new[a]['bbox'][v]*.0254,2) for v in ('minX','minY','maxX','maxY')])
