"""Offline schematic-to-netlist topology and static arithmetic. No device I/O."""
from collections import defaultdict
import json,sys
import verify_portable as audit
if not __debug__:raise SystemExit('Do not run with -O')
def parts():
 return {q['props']['Designator']:q for q in audit.load('sch-netlist.json')['components'].values()}
def proof(c):
 checked=set();buses=defaultdict(set)
 for ref,d in c.items():
  for pin,q in d['pinInfoMap'].items():
   if q['net']:buses[q['net']].add(ref+'.'+pin)
 def check(ref,expected,*,model=None,value=None):
  d=c[ref];assert ref not in checked
  actual={int(pin):q['net']for pin,q in d['pinInfoMap'].items()}
  assert actual==dict(enumerate(expected,1)),(ref,actual,expected)
  if model is not None:assert d['props']['Manufacturer Part']==model,ref
  if value is not None:assert d['props']['Value']==value,ref
  checked.add(ref)
 g='GND';v='VBAT_3S';aux='VCC5V0_SYS'
 check('J6',[g,v,'',''],model='XT60PW-M')
 assert buses[v]=={'J6.2','F1.1','F2.1','F3.1','F4.1'}
 assert not any('TPS56A37'in str(q['props'].get('Manufacturer Part')) for q in c.values())
 check('F4',[v,'VIN_AUX'],model='0451003.MRL')
 check('U10',['$8N128',g,'$8N126','EN_AUX','VIN_AUX','$8N127'],model='SY8113BADC')
 check('C4',['$8N127','$8N128'],value='100nF')
 check('C5',['$8N126',aux],value='22pF')
 check('C6',[g,aux],value='100nF')
 for j in [7,8,9]:check('C'+str(j),[g,'VIN_AUX'],value='100nF'if j==9 else'10uF')
 check('C18',[g,'EN_AUX'],value='100nF')
 check('C19',[g,aux],value='22uF')
 check('R5',['VIN_AUX','PWR_ON'],value='100kΩ')
 check('R6',['$8N126',aux],value='220kΩ')
 check('R19',[g,'$8N126'],value='30kΩ')
 check('R20',[g,'EN_AUX'],value='47kΩ')
 check('U7',['PWR_ON','EN_AUX',g],model='SS-12M12G5')
 check('L4',['$8N127',aux],value='3.3uH')
 check('CN16',[aux,g])
 check('SW1',['FAN_5V',aux,''])
 check('C3',[g,'FAN_5V'],value='100nF')
 check('D60',['FAN_5V',g],model='1N4148WS')
 check('CN15',['FAN_5V',g])
 check('C2',['+7V4_LEFT',g],value='220uF')
 for i,leg in enumerate(['LEFT','RIGHT','HEAD']):
  n=lambda prefix:prefix+'_'+leg
  vin,sw,bst,boot,csp,fb,trim,out,en=map(n,['VIN','SW','BST','BOOT','CSP','FB','TRIM','+7V4','EN'])
  u=f'U{4+i}';l=f'L{1+i}';r=f'R{27+i}';j=f'J{3+i}'
  cap=lambda a:f'C{10+i*10+a}'
  upper,lower=f'R{9+i*3}',f'R{10+i*3}'
  check(f'F{1+i}',[v,vin],model='0451010.MRL')
  check(u,[g,g,g,'','',vin,vin,vin,'',bst,'',sw,sw,sw,'',fb,csp,out,en,'',g,vin,sw],model='NDP23A5QB')
  names=[q['name']for k,q in sorted(c[u]['pinInfoMap'].items(),key=lambda z:int(z[0]))]
  assert names=='GND GND GND NC NC VIN VIN VIN NC BST NC SW SW SW NC FB CSP CSN EN FS PAD1 PAD2 PAD3'.split()
  check(f'R{8+i*3}',[bst,boot],value='22Ω')
  check(cap(0),[boot,sw],value='100nF')
  for a,val in [(1,'22uF'),(2,'22uF'),(3,'100nF'),(7,'220uF')]:check(cap(a),[vin,g],value=val)
  check(l,[sw,csp],value='6.8uH',model='XAL1010-682MED')
  check(cap(4),[csp,g],value='1000uF',model='16SVPF1000M')
  check(cap(5),[csp,g],value='2.2uF')
  check(upper,[fb,csp],value='63.4kΩ')
  check(lower,[fb,trim],value='9.53kΩ')
  check(f'RP{1+i}',[trim,g,g],value='1kΩ',model='3296W-1-102LF')
  check(f'R{21+i*2}',[en,aux],value='1kΩ')
  check(f'R{22+i*2}',[en,g],value='1kΩ')
  check(r,[csp,out],value='1.5mΩ',model='HIDD25NR0015F')
  check(j,[out,g],model='EZD_W16_P44')
  assert buses[out]=={r+'.2',j+'.1',u+'.18'}|({'C2.1'}if i==0 else set())
  assert buses[csp]=={r+'.1',l+'.2',cap(4)+'.1',cap(5)+'.1',u+'.17',upper+'.2'}
  assert buses[sw]=={u+'.'+str(pin)for pin in (12,13,14,23)}|{l+'.1',cap(0)+'.2'}
  assert buses[fb]=={upper+'.1',lower+'.1',u+'.16'}
  assert buses[trim]=={lower+'.2',f'RP{1+i}.1'}
  assert buses[en]=={u+'.19',f'R{21+i*2}.1',f'R{22+i*2}.1'}
  assert buses[vin]=={u+'.'+str(pin)for pin in (6,7,8,22)}|{f'F{i+1}.2'}|{cap(k)+'.1'for k in (1,2,3,7)}
  check(['U9','U2','U3'][i],['DATA','',g],model='292253-3')
 assert buses[aux]=={'C19.2','C6.2','C5.2','R6.2','L4.2','CN16.1','SW1.2','R21.2','R23.2','R25.2'}
 return sorted(checked)
def nominal(rp,vref=1.0,upper=63400.,lower=9530.):
 return vref*(1.+upper/(lower+rp))
def trim(target,vref=1.,upper=63400.,lower=9530.):
 return upper/(target/vref-1.)-lower
def report():
 checked=proof(parts())
 limits=[.98,1.02];rset=trim(7.4)
 rp=[trim(7.4,ref,63400*(1+s*.001),9530*(1-s*.001))for ref,s in zip(limits,[-1,1])]
 margins=[nominal(rset,ref,63400*(1+s*.001),9530*(1-s*.001))for ref,s in zip(limits,[-1,1])]
 bounds=[nominal(1100,.98,63400*.999,9530*1.001),nominal(0,1.02,63400*1.001,9530*.999)]
 assert all(0<k<900 for k in rp) and max(bounds)<8.4
 assert all(abs(nominal(t)-u)<1e-12 for t,u in [(rset,7.4),(trim(7.3),7.3)])
 loads=[]
 for name,per,aux in [('rated',.9,15.),('stall_high',2.2,15.)]:
  currents=[per*k for k in [5,5,4]]
  for vin,eff in [(12.6,.90),(11.1,.90),(10.,.90),(9.,.85)]:
   loads.append(dict(case=name,servo_count=14,channels_A=currents,aux_W=aux,battery_V=vin,efficiency=eff,
                  battery_A=(sum(currents)*7.4+aux)/(vin*eff),branch_inputs_A=[i*7.4/(vin*eff)for i in currents],
                  shunt_max_W=max(currents)**2*.0015))
 return dict(checked_count=len(checked),checked_refs=checked,nominal_min_V=nominal(1000),nominal_max_V=nominal(0),
        target_V=7.40,target_RP_ohm=rset,output_V_at_fixed_RP=margins,required_RP_at_extremes_ohm=rp,trim_endpoint_corners_V=bounds,
        equations="V_CSP=Vref*(1+63400/(9530+RP)), V_CSN=V_CSP-0.0015*I",assumptions="VREF 0.98..1.02, upper/lower ±0.1%, pot total ±10% assumed, no wiper/contact residual, no transients, no load regulation or thermal coupling",
        case=loads,input_protection_qualified=False,output_protection_qualified=False,board_ampacity_qualified=False)
def negative():
 for ref,pin,val in [('U4',21,'SW_LEFT'),('U5',16,'CSP_RIGHT'),('U6',17,'+7V4_HEAD'),('RP1',2,''),('J4',1,'VBAT_3S'),('C34',1,'+7V4_HEAD'),('R24',1,'GND'),('F1',1,'VIN_LEFT'),('U3',2,'+7V4_HEAD')]:
  c=parts();c[ref]['pinInfoMap'][str(pin)]['net']=val
  try:proof(c)
  except AssertionError:continue
  raise ValueError('missed fault '+ref)
if __name__=='__main__':
 result=report();negative()
 if '--json'in sys.argv:print(json.dumps(result,ensure_ascii=False,indent=2))
 else:print('PASS',result['checked_count'],'power and interface parts. 9 negative checks detected. Static topology only.')

