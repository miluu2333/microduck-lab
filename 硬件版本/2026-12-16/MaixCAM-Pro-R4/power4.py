from init4 import *
from copy import deepcopy
p='a4b16487bf9f45ee9432eb75375280d4'
pcb='23c5256d99aa8861'
pages={'io':'432d64cc00b9a43e','bus':'31f5d04248f75875','a':'16beb76fd48a74ce','b':'4700b65b0f49c798','c':'a36eb9afa6a79e0a','usb':'1f1beee7d10234d3'}
fifth='e5cbce4be36ece02'
net='+7V4_SERVO'
newname={'a':'7V4 并联 A · NDP23A5QB','b':'7V4 并联 B · NDP23A5QB'}
oldnets={'+7V4_LEFT','+7V4_RIGHT','+7V4_HEAD'}
gone=set('F3 U6 R29 L3 C30 C31 C32 C33 C34 C35 C37 R14 R15 R16 RP3 R25 R26'.split())
added={'C40':'C17','C41':'C17','C42':'C27','C43':'C27'}
def pins(c):return {m['padNumber']:m['net'] for m in c['pads']}
n0={r:pins(c)for r,c in a.items()}
n1={r:{k:(net if v in oldnets else v) for k,v in ns.items()} for r,ns in n0.items()if r not in gone}
for r,j in added.items():n1[r]=n0[j].copy()
def nets(filename):
 d=read(read(filename)['result']['artifactPath'])
 assert d['projectId']==p
 parts={v['props']['Designator']:v for v in d['components'].values()}
 assert len(parts)==len(d['components'])
 x={r:{k:f.get('net','') or ''for k,f in c['pinInfoMap'].items()}for r,c in parts.items()}
 return parts,x
def readc(name,fn='s-{}.json'):
 d=read(fn.format(name))
 assert d['ok'] and d['context']['projectUuid']==p and d['context']['documentUuid']==pages[name],d.get('context')
 return d['result']['components']
def groupby(name,fn='s-{}.json'):
 return {c['designator']:c for c in readc(name,fn) if c.get('designator')}
def preflight():
 initial,n=nets('net0.json')
 assert set(n)==set(n0)
 print('net diff',[(r,v,n0[r]) for r,v in n.items() if v!=n0[r]][:4])
 assert all(d['parent']==fifth for d in read('docs.json')['documents'] if d['uuid'] in pages.values())
 assert set(groupby('c'))==gone and len(read('t-c.json')['result']['texts'])==0
 assert set(n1)==set(n0)-gone|set(added)
 assert {(r,k)for r,v in n1.items()for k,n in v.items()if n==net}=={(r,'1')for r in ['J3','J4','J5','C2']}|{(r,'2')for r in ['U9','U2','U3','R27','R28']}|{(r,'18')for r in ['U4','U5']}
 assert not {s for v in n1.values()for s in v.values() if s.endswith('_HEAD') or s in oldnets}
 assert not any(x[1].endswith('_HEAD') or x[1] in oldnets for x in traces)
 assert not gone&fixed
 print('planned',len(n1),'parts',len(gone),'removed',len(added),'new')
def plan(k,libid=None):
 name=pages[k]
 s=readc(k)
 flags=[c for c in s if c['componentType']=='netflag' and c['net'] in oldnets]
 steps=[]
 def add(action,**payload):steps.append(dict(id='step%02d'%(len(steps)+1),action='schematic.'+action,payload=payload))
 assert len(flags)==(6 if k=='bus' else 1)
 assert not any(w['net'] in oldnets for w in read('s-'+k+'.json')['result']['wires'])
 add('primitives.delete',primitiveIds=[v['primitiveId']for v in flags])
 for v in flags:add('netflag.create',kind='power',net=net,**{f:v[f]for f in ('x','y','rotation')})
 if k!='bus':
  assert libid
  old=groupby(k)['C17' if k=='a'else 'C27']
  assert old['supplierId']=='C48970398'
  for r,x in zip([r for r,c in added.items()if c==old['designator']],[60,165]):
   add('component.place',libraryUuid=libid[0],uuid=libid[1],x=x,y=390,designator=r,rotation=90)
   for y,t in [(410,450),(370,330)]:
    pts=[[x,y],[x,t]]
    if x<120:pts.append([120,t])
    add('wire.create',points=pts)
 jsonplan=dict(version=1,meta=dict(name='EZD_R4_'+k,project=p,doc=name),steps=steps)
 save('rewrite-'+k+'.json',jsonplan)
 if k=='bus':
  f=read(r2/'build/frame-bus.json')
  f['frames']=[q for q in f['frames'] if q['id']=='ezd-lands']
  f['frames'][0].update(title='共用 7.4 V    J3 左腿   J4 右腿   J5 头颈    1 正极    2 GND    手焊线束，禁贴片',fontSize=13)
 else:
  shunt=27 if k=='a'else 28
  label='A' if k=='a' else 'B'
  alias='LEFT' if k=='a' else 'RIGHT'
  f=dict(schemaVersion=1,documentId=name,frames=[dict(id='ezd-rail-'+k,
    title=f'通道 {label}   {alias} 为本路内部信号后缀    R{shunt} 后端并入 +7V4_SERVO    分别调压，带载校核均流',
    rect=dict(minX=55,minY=738,maxX=1125,maxY=795),titleX=80,titleY=777,fontSize=16,color='#235775',lineType=1)])
 save('frame-'+k+'.json',f)
def verifylist(k,template='out-{}-list.json'):
 before=groupby(k);after=groupby(k,template)
 extra={r for r,c in added.items()if c in before}
 assert set(after)==set(before)|extra,(set(after)^set(before),extra)
 for r,c in before.items():
  assert all(c.get(f)==after[r].get(f)for f in ('primitiveId','designator','x','y','rotation','mirror','manufacturerId','supplierId','addIntoBom','addIntoPcb','footprint')),r
 for r in extra:
  c=after[r]; s=before[added[r]]
  assert all(c.get(f)==s.get(f) for f in ('rotation','mirror','manufacturerId','supplierId','addIntoBom','addIntoPcb')),r
  assert c['otherProperty']['Value']=='220uF'
  assert {(m['pinNumber'],round(m['x'],6),round(m['y'],6))for m in c['pins']}=={('1',c['x'],410),('2',c['x'],370)}
  assert c['footprint']['name']==s['footprint']['name']
 fl=[v['net']for v in readc(k,template)if v['componentType']=='netflag']
 assert not oldnets&set(fl) and fl.count(net)==(6 if k=='bus'else 1)
 print(k,'retained',len(before),'extra',extra,'bus flags',fl.count(net))
if __name__=='__main__':
 preflight()
 if len(sys.argv)>1 and sys.argv[1]=='check':verifylist(sys.argv[2])
 else:
  plan('bus')
  if len(sys.argv)>2:
   for k in ('a','b'):plan(k,sys.argv[1:3])

