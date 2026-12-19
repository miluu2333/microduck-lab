import mod,json
from mod import D,S,load
mod.W='a44ceeb6-1321-453d-b9ff-bb36564c81af';run=mod.run
x=load('ttl-geometry.json')['result']; sig={'SERVO_DATA','SERVO_TX_DRV','MAIX_SERVO_DIR','MAIX_UART1_RX'};keep={(380,525),(255,535)}; ends={(a['x'],a['y']) for a in x['components'] if a.get('net') in sig} -keep
ids=[a['primitiveId'] for a in x['components'] if (a['x'],a['y']) in ends and a['componentType'] in ('netport','netflag')]+[w['primitiveId'] for w in x['wires'] if {(w['x0'],w['y0']),(w['x1'],w['y1'])}&ends];assert len(ids)==22,(len(ids),ends)
paths={'MAIX_SERVO_DIR':[[[380,525],[380,480],[520,480],[520,515],[480,515]],[[320,385],[295,385],[295,480],[380,480]]], 'MAIX_UART1_RX':[[[255,535],[245,535],[245,355],[485,355],[485,385],[500,385]]], 'SERVO_TX_DRV':[[[480,535],[555,535],[555,600],[655,600]]], 'SERVO_DATA':[[[695,600],[800,600],[800,680],[860,680]],[[800,600],[800,540],[860,540]],[[800,540],[800,400],[860,400]],[[480,525],[570,525],[570,495],[765,495],[765,540],[800,540]],[[680,385],[650,385],[650,495]] ]};run('sch','prim-delete','--ids',','.join(ids),doc=S)
for n,ps in paths.items():
 for pp in ps:run('sch','wire','--net',n,'--points',json.dumps(pp),doc=S)
run('sch','save',doc=S)
for cmd in ['read','bridge-check']:(D/('ttl-final-'+cmd+'.json')).write_text(run('sch',cmd,doc=S),encoding='utf8')
