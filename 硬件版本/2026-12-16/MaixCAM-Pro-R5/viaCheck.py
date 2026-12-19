from foot5 import *
def viaaudit(tag,verbose=True):
 q=read(tag+'.json')
 src=read_export(tag+'.epro2')['docs'][pcb]['rows']
 vd=kind('VIA',src)
 assert set(vd)=={m['primitiveId']for m in q['copper']['vias']}
 flags={}
 for m in read(tag+'-check.json')['findings']:
  if m['type']!='via-in-pad':continue
  key=m['primitives'][0];flags[key]=m
 blocks=list(map(precise,pads))
 gs=sh.STRtree(blocks)
 keys=list(pads)
 results=[];mis=[]
 for key,row in vd.items():
  x,y=row['centerX']*u,row['centerY']*u;rh=row['holeDiameter']*u/2;rc=row['viaDiameter']*u/2
  p=P(x,y);s=gs.nearest(p);gap=blocks[s].distance(p)
  res=dict(id=key,n=row['netName'],x=round(x,6),y=round(y,6),hole=round(rh*2,6),od=round(rc*2,6),nearest=keys[s],pad_to_hole_mm=round(gap-rh,6),pad_to_ring_mm=round(gap-rc,6),advisory='')
  if key in flags:res['advisory']=flags[key]['designator']
  results.append(res)
  if gap-rc<.04:mis.append(res)
 assert set(flags)<=set(vd)
 save(tag+'-via-audit.json',results)
 if verbose:
  print('vias/check/advisories/physical pads',len(results),len(flags),len(mis),len(pads))
  print('min gap',min(results,key=lambda q:q['pad_to_ring_mm']));print('flags',Counter(q['advisory']for q in results if q['advisory']))
  print('issues',mis[:3])
 return results
if __name__=='__main__':viaaudit(sys.argv[1])

