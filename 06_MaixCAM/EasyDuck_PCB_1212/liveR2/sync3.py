from map3 import *
from live3 import ee,proj
L={c['lcsc']:c for c in load('R3/lookup')['components']}
def add(r,x,y,layer=1,angle=0,alias=None,uid=None):
 q=props[r];d=L[q['Supplier Part']];assert d['manufacturerId']==q['Manufacturer Part'] and len(d['uuid'])==32
 assert {str(p['num'])for p in s[q['Footprint']]['PAD'].values()}==set(N[r]),r
 return ('pcb.add_component',dict(libraryUuid=d['libraryUuid'],uuid=d['uuid'],x=x,y=y,rotation=angle,layer=layer,uniqueId=uid or q['Unique ID'],designator=alias or r,nets=N[r]))
def book(n,steps):
 data=dict(version=1,meta=dict(name=n,project=proj,doc=pcb),steps=[dict(id='op'+str(j+1),action=k,payload=v) for j,(k,v) in enumerate(steps)])
 Path('R3/'+n+'.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
def pcs(n):
 a=load('R3/'+n)['components'];p={m['designator']:m for m in a};assert len(a)==len(p)==len(set(m['uniqueId'] for m in a));return p
def check(r,m):
 q=props[r]; assert m['uniqueId']==q['Unique ID'] and m['supplierId']==q['Supplier Part'] and m['manufacturerId']==q['Manufacturer Part'],(r,m['uniqueId'],m.get('supplierId'),m.get('manufacturerId'));assert N[r]=={p['padNumber']:p.get('net','') for p in m['pads']},(r,N[r],[(p['padNumber'],p['net'])for p in m['pads']])
if __name__=='__main__':
 a=pcs('pcbinit');assert len(a)==69 and 'CN16' not in a;print(b['copper']['regions'].__str__()[:510]);print([r for r in need if {str(p['num'])for p in s[props[r]['Footprint']]['PAD'].values()}!=set(N[r])]);book('testsync',[add('CN16',3250,2050,2)])
