from match import *
def gen(p):
 old='neat'+p.upper();tag='direct'+p.upper();pl=book(p,tag)
 d=cp(old,p)['result'];z=items(old,p);r='F1'if p=='a'else 'F2'
 assert xy(z[r])=={'1':(160,550),'2':(200,550)}
 ws=[k for k,v in wires(p,old).items() if 550 in v];assert len(ws)==2
 flags=[v['primitiveId']for v in d['components']if v['componentType']=='netflag'and(v['x'],v['y'])in [(95,550),(640,570)]]
 assert len(flags)==2
 push(pl,'primitives.delete',primitiveIds=ws+flags+[z[r]['primitiveId']])
 for x,y in [(120,510),(640,570)]:push(pl,'netflag.create',kind='power',net='VBAT_3S',x=x,y=y,rotation=0)
 for pts in [[[120,510],[120,450],[490,450]],[[120,410],[120,450]],[[210,410],[210,450]],[[290,410],[290,450]],[[490,460],[440,460],[440,450]],[[490,440],[440,440],[440,450]]]:
  push(pl,'wire.create',points=pts)
 save(tag+'.book.json',pl)
def check(p):
 tag='direct'+p.upper();old=pd(nlist('neatB-net.json'));t=nlist(tag+'-net.json')
 for q in ('ab' if p=='b'else 'a'):
  del old['F1' if q=='a'else 'F2']
  for pins in old.values():
   for k,v in pins.items():
    if v==('VIN_LEFT'if q=='a'else 'VIN_RIGHT'):pins[k]='VBAT_3S'
 m=pd(t);print(len(t),sum(len(v)for v in m.values()),str([(r,m.get(r),v)for r,v in old.items()if m.get(r)!=v])[:500])
 assert m==old
 for r in t:assert t[r]['props']==nlist_cache[r]['props']
 def get(k):return read(f'{tag}-{p}-{k}.json')
 print(get('read')['result']['check']['summary'],get('drc')['result']['summary'])
 assert get('read')['result']['check']['summary']['total']==0 and get('bridge-check')['result']['passed']and get('layout-lint')['ok'] and get('drc')['result']['passed']
nlist_cache=nlist('neatB-net.json')
if __name__=='__main__':globals()[sys.argv[1]](sys.argv[2])
