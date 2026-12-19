from match import *
def verify(fn,which='ab'):
 t=nlist(fn);expect=pd(before)
 for p in which:
  n=int(p=='b');s=['LEFT','RIGHT'][n]
  for r in gone[p]:del expect[r]
  expect[f'U{4+n}']['19']=''
  expect[f'R{9+3*n}']={'1':'TRIM_'+s,'2':'CSP_'+s}
  expect[f'R{10+3*n}']={'1':'GND','2':'FB_'+s}
  expect[f'RP{n+1}']={'1':'TRIM_'+s,'2':'TRIM_'+s,'3':'FB_'+s}
  for r,num in new[p].items():
   v=spec(num);o=t[r]['props']
   assert o['Supplier Part']==num and o['Manufacturer Part']==v['mpn'],(r,num,o.get('Supplier Part'))
 actual=pd(t);issues=[(k,v,actual.get(k))for k,v in expect.items()if actual.get(k)!=v]
 print(len(t),sum(len(v)for v in actual.values()),'issues',len(issues),str(issues)[:600],set(t)-set(expect))
 print('UID differences',[r for r in t if r not in before or t[r]['props']['Unique ID']!=before[r]['props']['Unique ID']])
 assert actual==expect
 assert all(t[r]['props']['Unique ID']==before[r]['props']['Unique ID']for r in t)
def logs(tag,p):
 for k in ['read','bridge-check','layout-lint','drc']:
  f=Path(f'{tag}-{p}-{k}.json')
  if f.exists() and f.stat().st_size:
   d=read(f);o=d.get('result',d);print(k,str(o.get('check',o).get('summary'))[:350])
   if k=='drc':print([(x['rule'],str(x['raw'])[:85])for x in o['violations'][:5]])
if __name__=='__main__':
 tag,p=sys.argv[1:3];logs(tag,p);verify(tag+'-net.json',sys.argv[3])
