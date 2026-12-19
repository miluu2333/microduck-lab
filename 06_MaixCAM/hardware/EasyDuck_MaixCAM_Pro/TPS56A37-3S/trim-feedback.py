from draw import *
from wire import expected

def update(i):
 p=pages[i]; tag=N[i]; rr='R'+str(10+3*i); rp='RP'+str(i+1); private='TRIM_'+tag
 def parts():return {c['designator']:c for c in capture(p) if c.get('designator')}
 current=parts()
 if rp not in current:run('sch','place','--lib','0819f05c4eef4c71ace90d822a990e87','--uuid','b805ff97d71744a28198f303ca02e225','--designator',rp,'--x',175,'--y',440,p=p)
 if current[rr]['supplierId']!='C705800':run('sch','replace','--id',current[rr]['primitiveId'],'--lcsc','C705800',p=p)
 current=parts();pins={v['pinNumber']:v for v in current[rr]['pins']};assert (pins['1']['x'],pins['1']['y'])==(270,475),pins
 if pins['1']['net']=='GND': run('sch','disconnect','--pin',rr+':1',p=p)
 current=parts();assert next(v for v in current[rr]['pins'] if v['pinNumber']=='1')['net'] in ['',private]
 wires=[(private,[[270,475],[180,475],[180,460]]),('GND',[[165,440],[145,440],[145,400],[180,400],[180,420]])];
 if next(v for v in current[rp]['pins'] if v['pinNumber']=='1')['net']!=private:run('sch','wire','--net',private,'--points',json.dumps(wires[0][1]),p=p)
 for idx,direct in [('2','left'),('3','down')]:
  if next(v for v in current[rp]['pins'] if v['pinNumber']==idx)['net']!='GND':run('sch','connect','--pin',rp+':'+idx,'--kind','ground','--net','GND','--direction',direct,'--offset',20,p=p)
 run('sch','save',p=p)
 current=parts();exp=expected(i);exp[rr][0]=private;exp[rp]=[private,'GND','GND'];assert current[rp]['supplierId']=='C57089'; assert current[rr]['supplierId']=='C705800';bad=[]
 for ref,pins in exp.items():
  for v in current[ref]['pins']:
   if v['net']!=pins[int(v['pinNumber'])-1]:bad.append([ref,v['pinNumber'],v['net'],pins[int(v['pinNumber'])-1]])
 store('trim-readback-'+tag+'.json',current);print(tag,bad,flush=True);assert not bad
if __name__=='__main__':
 for i in map(int,sys.argv[1:]):update(i)

