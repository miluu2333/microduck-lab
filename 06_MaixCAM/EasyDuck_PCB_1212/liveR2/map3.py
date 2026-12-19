from build import *
f=Path(load('R3/netinfo')['artifactPath']);net=json.loads(f.read_text(encoding='utf8'));s=get('R3/EasyDuck_R3_SCH.epro2');comp={v['props']['Designator']:v for k,v in net['components'].items()}
N={r:{k:v['net'] for k,v in c['pinInfoMap'].items()}for r,c in comp.items()}
props={r:c['props'] for r,c in comp.items()};old={c['attrs'].get('Unique ID'):at(s[pcb])[i]['Designator'] for i,c in s[pcb]['COMPONENT'].items()};b=json.load(open('nowpcb.json',encoding='utf-8-sig'));bb={c['designator']:c for c in b['components']}
need=[r for r,q in props.items() if q['Unique ID']not in old or N[r]!={p['padNumber']:p.get('net','') for p in bb[r]['pads']}]; codes=sorted(set(props[r]['Supplier Part'] for r in need));missing=[r for r in need if len(s[props[r]['Device']]['META']['META'].get('source','').split('|')[0])!=32]
if __name__=='__main__':
 print(len(need),need);print(','.join(codes));print('missing',sorted(set(props[r]['Supplier Part'] for r in missing)))
 for r in ['J1','J2','J7','R1','R4','R18','R2','R3','R17','U1','U7','SW1','U10','CN16','U4','U5','U6','R14','U9','U2','U3']:print(r,N[r]);
 for r in sorted(set(missing),key=lambda r:props[r]['Supplier Part']):
  q=props[r]; f=s[q['Footprint']]['META']['META'];print(r,q['Supplier Part'],f['title'],f.get('source','')[:34])
