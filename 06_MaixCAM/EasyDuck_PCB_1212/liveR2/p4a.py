from r4tools import *
switch(pwr);f=snapshot('pwr0',pwr);p=pinrows('R4/pwr0');show4('pwr0',['L4','R20','R5','U7','SW1','F4']); ww={w['primitiveId']:w['net'] for w in f['wires']};print(ww)
ids='1359326286f9f3da 3f3e01de6b411833 39d3e783968f4b10 6a26d529e97faa58 aa13f07fc33e634d'.split();assert all(k in ww for k in ids) and p['U7']['primitiveId']=='086ac37a9907d93a';ids+=[p['U7']['primitiveId'],'a2722857d4935bd1','ccd59062cdfd0c9c'];steps=[delete(ids),wire('AUX_2S',465,720,385,720),wire('EN_AUX',380,325,395,325,395,300),add4('C408409','L41',805,685),add4('C59461','C40',955,685)]
go('power4a',pwr,steps);snapshot('pwr1',pwr);show4('pwr1',['L41','C40','U10','F4','R5','R20'])
