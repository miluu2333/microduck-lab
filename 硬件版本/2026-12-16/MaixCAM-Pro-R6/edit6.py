from candidate6 import *
from collections import Counter
lib=read('selection6.json')
changes={'a':dict(R8='C427230',R9='C852877',R10='C2692921',C10='C307331',C17='C48970311',RP1='C50204'),'b':dict(R11='C427230',R12='C852877',R13='C2692921',C20='C307331',C27='C48970311',RP2='C50204')}
gone={'a':['C40','C41','C13'],'b':['C42','C43','C23']}
def nlist(f):
 q=read(f)
 fn=q['result']['artifactPath']
 data=read(fn);assert data['projectId']==project
 byref={v['props']['Designator']:v for v in data['components'].values()}
 assert len(byref)==len(data['components'])
 return byref
before=nlist('base-fullnet.json')
def pd(struct):return {ref:{str(id):r['net']or''for id,r in o['pinInfoMap'].items()}for ref,o in struct.items()}
def cp(p,suf):return read(f'{p}-{suf}-list.json')
def xy(o):return {str(pin['pinNumber']):(round(pin['x'],3),round(pin['y'],3))for pin in o['pins']}
def uid(o):return o['uniqueId']
def inspectf(filename,p):
 q=read(filename)
 assert q['ok']and q['context']['projectUuid']==project and q['context']['documentUuid']==pages[p]and q['result']['wiresAvailable']
 return q
def signature(q):
 z=q['result']; assert z['count']==len(z['components'])
 cols=['componentType','designator','net','x','y','mirror','rotation','uniqueId','supplierId','manufacturerId','name','addIntoBom','addIntoPcb']
 def spec(c):return ([c.get(i)for i in cols],xy(c),c.get('otherProperty',{}).get('Value'),c.get('footprint',{}).get('uuid')if c.get('footprint')else None)
 return {'parts':{o['primitiveId']:spec(o) for o in z['components']},'wires':{o['primitiveId']:(o['net'],o['rawLine']) for o in z['wires']}}
def gate(p,prior,tag):
 a=signature(inspectf(f'{prior}-{p}-list.json',p));wat=signature(inspectf(f'{tag}-gate.json',p))
 for k in ['parts','wires']:
  delta=[x for x in set(a[k])|set(wat[k]) if wat[k].get(x)!=a[k].get(x)]
  if delta:print(k,delta[:5],str(a[k].get(delta[0]))[:120],str(wat[k].get(delta[0]))[:120])
  assert not delta
 print('FRESH',p,len(a['parts']),len(a['wires']))
def book(p,tag):return dict(version=1,meta=dict(name=tag,doc=pages[p],project=project),steps=[])
def push(plan,action,**payload):
 s=plan['steps'];s.append(dict(id='s%03d'%(len(s)+1),action='schematic.'+action,payload=payload))
def make_replace(p,prior,tag,which):
 base=items('base',p);snap=items(prior,p)
 pl=book(p,tag)
 for r0 in which.split(','):
  src=base[r0];curr=snap[r0];num=changes[p][r0];spec=lib[num]
  assert uid(src)==uid(curr)==before[r0]['props']['Unique ID']and curr['supplierId']==src['supplierId']
  assert spec==symdata(num)
  new={k:v[:2]for k,v in spec['pins'].items()}
  assert set(new)==set(xy(src))
  assert spec['val']==src['otherProperty']['Value'] or (spec['val']=='470uF'and src['otherProperty']['Value']=='220uF')
  assert src['supplierId']!=spec['number']and spec['footprint']in ['C0402','R0402','RES-ADJ-SMD_3224W','CAP-TH_BD8.0-P3.50-D0.6-FD']
  push(pl,'component.replace',primitiveId=curr['primitiveId'],deviceUuid=spec['deviceUuid'],deviceLibraryUuid=spec['deviceLibraryUuid'])
  print(r0,curr['manufacturerId'],'->',spec['mpn'],spec['number'],spec['val'])
 save(tag+'.book.json',pl)
if __name__=='__main__':
 op=sys.argv[1]
 if op=='gate':gate(*sys.argv[2:])
 if op=='replace':make_replace(*sys.argv[2:])

