from build import *
f=Path(load('R3/netinfo')['artifactPath']);net=json.loads(f.read_text(encoding='utf8'));s=get('R3/EasyDuck_R3_SCH.epro2');comp={v['props']['Designator']:v for k,v in net['components'].items()};print(len(comp),net.keys());print({k:str(v)[:320] for k,v in comp['J1'].items() if k!='props'});
for k in ['J1','J2','J7','U1','U7','SW1','U2','R5','C3','R17','R3','R2','U4','U5','U6','CN15','CN16','L4','U10','R18','R4','R1','R7']:
 c=comp[k];v=c['props'];print(k,v.get('Device'),v.get('Footprint'),v.get('Unique ID'),str(c.get('pins'))[:189]);
print('ids',collections.Counter(len(v['props'].get('Device',''))for v in comp.values()));print(str(net.get('nets'))[:380]);
