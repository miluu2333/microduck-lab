from wire import *
oldpower='7997ca34748db440';oldservo='31f5d04248f75875'
def lookup(p):return {(c.get('designator'),str(pin['pinNumber'])):pin['net'] for c in capture(p) for pin in c.get('pins',[]) if 'pinNumber' in pin}
def change(p,items):
 m=lookup(p); ops=[]
 for ref,num,net in items:
  old=m[ref,num];assert old in [net,'+6V_SERVO',''],(ref,num,old);ops.append({'pin':ref+':'+num,'net':net,'kind':'ground' if net=='GND' else 'power'})
 path='connections-'+p+'.json';store(path,{'connections':ops});run('sch','autoconnect','--spec',D/path,'--replace','--json',p=p,raw=True);run('sch','save',p=p); m=lookup(p);assert all(m[r,k]==n for r,k,n in items),m

def add_ports():
 part=run('lib','search','--query','C474950')['components'][0]; assert part['name']=='KF128-5.0-2P'
 for i,p in enumerate(pages):
  ref='J'+str(15+i); active=capture(p)
  if not any(c.get('designator')==ref for c in active):run('sch','place','--lib',part['libraryUuid'],'--uuid',part['uuid'],'--designator',ref,'--x',1060,'--y',400,p=p)
  jj=next(c for c in capture(p) if c.get('designator')==ref)
  if jj.get('supplierId')!='C474950':run('sch','replace','--id',jj['primitiveId'],'--lcsc','C474950',p=p)
  change(p,[(ref,'1','+7V4_'+N[i]),(ref,'2','GND')])
if __name__=='__main__':
 add_ports();change(oldservo,[('J3','2','+7V4_LEFT'),('J4','2','+7V4_RIGHT'),('J5','2','+7V4_HEAD'),('C2','1','VBAT_3S')]);change(oldpower,[('J6','2','VBAT_3S')]);print('Interfaces confirmed')


