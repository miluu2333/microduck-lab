from diff3 import *
f=load('R3/headers');p=pinrows('R3/headers');assert set(p)=={'J1','J2','J7'}
ids=[];steps=[]
for nr,name in [(1,'MAIX_3V3'),(2,'MAIX_3V3'),(3,'GND'),(4,'GND'),(6,'MAIX_SERVO_DIR')]:
 for ref in ('J2','J7'):
  q=next(m for m in p[ref]['pins'] if m['pinNumber']==str(nr));assert q['net']==f'H3_PIN{nr:02d}'
  x,y=round(q['x']),round(q['y']);sign=1 if nr%2==0 else -1
  flag=[v for v in f['components'] if v['componentType']=='netport' and v['x']==x+20*sign and v['y']==y];assert len(flag)==1;ids.append(flag[0]['primitiveId']);lines=[v['primitiveId'] for v in f['wires'] if round(v['y0'])==round(v['y1'])==y and {round(v['x0']),round(v['x1'])}=={x,x+20*sign}];assert len(lines)==1;ids+=lines;steps.append(wire(name,x,y,x+sign*65,y))
assert len(set(ids))==20
export('R3/h3edit',h2,[delete(ids)]+steps+[place('R3/pwrconn','CN16',360,380)])
print([(x['net'],x['points'])for a,x in steps]);
