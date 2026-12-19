from r4tools import *
active(pwr);applysteps('fixaux',pwr,[wire('EN_AUX',635,720,690,720),add4('C408409','L42',805,685),add4('C59461','C40',955,685)])
snapshot('pwr2',pwr);show4('pwr2',['L42','C40','U10','R20']);p=pinrows('R4/pwr2');assert p['L42']['supplierId']=='C408409' and all(abs(m['x']-805)==20 for m in p['L42']['pins']);st=[delete([p['L4']['primitiveId']]),mod(p['L42']['primitiveId'],designator='L4',x=670,y=345)]
for m in p['C40']['pins']:
 x,y=round(m['x']),round(m['y']);assert m['rotation'] in (0,180);st.append(wire('VCC5V0_SYS' if m['rotation']==0 else 'GND',x,y,x+(65 if m['rotation']==0 else -65),y))
applysteps('finishaux',pwr,st);nets=check('auxready',pwr);print(nets);assert nets['U10.6'] in (nets['L4.1'],nets['L4.2']) and nets['U10.4']==nets['R20.2']=='EN_AUX';save(pwr,'auxready');switch(hdr);snapshot('hdr0',hdr);p=pinrows('R4/hdr0');assert p['L41']['primitiveId']=='4fecd78629713220' and p['L41']['supplierId']=='C408409';applysteps('orphan',hdr,[delete(['4fecd78629713220'])]);nets=check('hdrok',hdr);assert not any(k.startswith('L41.')for k in nets);save(hdr,'hdrok')
