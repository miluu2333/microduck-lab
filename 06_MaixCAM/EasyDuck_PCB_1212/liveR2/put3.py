from lay3 import *
positions=json.load(open('R3/pos.json'));c0=pcs('four-stored');initial=json.load(open('R3/prelayout.json',encoding='utf-8-sig'));assert initial['semanticSha256']==json.load(open('R3/fresh4.json',encoding='utf-8-sig'))['semanticSha256'];assert all(c0[r]['primitiveId']==a[r]['primitiveId'] for r in a)
fixed=['J1','J2'];outer=['J6','U7','SW1','U9','U2','U3','J7','CN16','CN15','RP1','RP2','RP3'];inner=[r for r in positions if r not in fixed+outer]
for r,d in positions.items():put(r,*d)
def stage(n,rs):
 steps=[]
 for r in rs:
  x,y,ang,l=positions[r];assert not c0[r]['locked'];p=dict(x=round(x/u,4),y=round(y/u,4),rotation=ang)
  if c0[r]['layer']!=l:p['layer']=l
  steps.append(modify(c0[r],**p))
 book(n,steps)
def verify(fn,rs):
 c=pcs(fn);finalcheck(fn);errors=[]
 for r in rs:
  m=c[r];x,y,ang,l=positions[r];diff=max(abs(m['x']*u-x),abs(m['y']*u-y));bbox=[m['bbox'][k]*u for k in ['minX','minY','maxX','maxY']];db=max(abs(q-z)for q,z in zip(bbox,gg[r].bounds))
  if diff>.02 or m['layer']!=l or m['rotation']%360!=ang%360 or db>.1:errors.append((r,round(diff,2),m['layer'],m['rotation'],[round(k,2)for k in bbox],round(db,2)))
 print('delta',len(errors),errors[:15]);return errors
if __name__=='__main__':
 issues();stage('outer',outer);stage('inner',inner)
 r='CN16';c=c0[r];x,y,ang,l=positions[r];cand=dict(schemaVersion=1,units='mil',coordinateSemantic='footprint-anchor',minGapMil=6,apply=dict(project=proj,doc=pcb),modules=[dict(id='power-out',strategy='rigid',anchorRef=r,copperPolicy='ignore',members=[dict(ref=r,side='bottom',allowedRotationsDeg=[0,180])],search=dict(offsetsMil=[dict(xMil=x/u-c['x']+dx,yMil=y/u-c['y'],label='out'+str(dx)) for dx in [0,-15,15]],rotationDeltasDeg=[180]),pinAssignments=[])])
 Path('R3/mech.json').write_text(json.dumps(cand))
