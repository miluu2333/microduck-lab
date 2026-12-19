from no_lands import *
import layout4 as la
def offline(source='clean-parts.json',raw='clean.json'):
 t=parts(source);pcb76(t)
 b=read(raw)
 assert no_copper_change(b)
 assert {c['primitiveId']for c in b['components']}=={c['primitiveId'] for c in t.values()}
 changes=read('goal76.json')
 assert set(t)==set(changes)|fixed and not set(changes)&fixed
 steps=[]
 for r,(x,y,d,l) in changes.items():
  c=t[r]
  patch={k:v for k,v in dict(x=round(x/u,4),y=round(y/u,4),rotation=d,layer=l).items()if (ang(c[k])if k=='rotation'else c[k])!=v}
  if not patch:continue
  assert not c['locked'] and r not in fixed and d in (0,90,180,270)and l in (1,2)
  steps.append(mod(c,'set'+r,**patch))
 assert len(steps)==54
 la.startup(source,changes)
 assert not la.faults(),la.faults()
 for r in fixed:assert la.loc[r]==la.old_orig[r]
 print('54 target placements, unchanged copper. No conflict detected with traces, vias, fixed parts, mount and fan areas.')
 book('place76',steps);usebase('place76',source)
 for r in ['RP2','C17','F1','C40','C43','U4','U5']:
  c=t[r];x,y,d,l=changes[r]
  assert c['layer']==l and ang(c['rotation'])==d
  doc=dict(schemaVersion=1,units='mil',coordinateSemantic='footprint-anchor',minGapMil=6,apply=dict(project=p,doc=pcb),modules=[dict(id='m'+r,strategy='rigid',anchorRef=r,copperPolicy='ignore',members=[dict(ref=r,side='top'if l==1 else'bottom',allowedRotationsDeg=[d])],search=dict(offsetsMil=[dict(xMil=round(x/u-c['x']+dx,4),yMil=round(y/u-c['y'],4),label='d'+str(dx)) for dx in [0,-7,7]],rotationDeltasDeg=[0]),pinAssignments=[])])
  save('module-'+r+'.json',doc)
def placed(fn,raw,strict=True):
 t=parts(fn)
 pcb76(t,True)
 b=read(raw);assert no_copper_change(b)
 changes=read('goal76.json')
 missed=[(r,tuple(round(z,4) for z in (c['x']*u,c['y']*u,ang(c['rotation']),c['layer'])),changes[r])for r,c in t.items() if r in changes and any(abs(v-k)>.00004 for v,k in zip((c['x']*u,c['y']*u,ang(c['rotation']),c['layer']),changes[r]))]
 print('mismatch',len(missed),missed[:14]);assert not missed or not strict
 la.startup(fn)
 print('Geometric review',la.faults());la.assembly()
 if strict:assert not la.faults()
if __name__=='__main__':
 if len(sys.argv)==1:offline()
 else:placed(sys.argv[1]+'-parts.json',sys.argv[1]+'.json',len(sys.argv)<3)

