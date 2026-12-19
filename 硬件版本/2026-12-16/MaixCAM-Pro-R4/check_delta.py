from match4 import *
def sig(t):
 return {r:(c['primitiveId'],uid(c),row(c),c['locked'],c['addIntoBom'],c['manufacturerId'],c.get('supplierId',''),c['name'],padgeo(c),net_key(c))for r,c in t.items()}
def baseline(tag,prev):
 x=parts(prev)
 z=parts('start-'+tag+'.json')
 y=sig(x);b=sig(z)
 assert y==b,[(k,y.get(k,[])[:3],b.get(k,[])[:3]) for k in set(y)|set(b) if y.get(k)!=b.get(k)][:8]
 return z
def stage_check(t):
 guard_base({r:t[r]for r in a})
 extras=set(t)-set(a)
 assert extras<=set(added)|set(stages.values()),extras
 for r in station:
  if stages.get(r,r)in extras:verify_add(t,r,False)
 return extras
if __name__=='__main__':
 name=sys.argv[1]
 prev={'add-sample':'end-add-in.json','add-match':'end-add-sample.json'}
 if Path('commit-baselines.json').exists():prev.update(read('commit-baselines.json'))
 t=baseline(name,prev[name])
 if name.startswith('add-'):
  extra=stage_check(t)
  assert all(s['payload']['designator'] not in t for s in read(name+'.json')['steps'])
  print('has',len(extra),'items in review')
 print('unchanged baseline',name,len(t))

