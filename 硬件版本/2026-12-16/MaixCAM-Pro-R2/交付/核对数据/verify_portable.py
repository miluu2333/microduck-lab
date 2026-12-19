"""本地只读复核。Python 3.10+，标准库，不使用 EDA、网络或设备。
按导出文件构造两张原理图的独立连接图，对照嘉立创原理图网表、PCB 焊盘和修改前的原生归档。
默认运行 python -B verify_portable.py。--json 打印完整证据。"""
import json,sys,math,hashlib
from collections import defaultdict,Counter
from pathlib import Path
if not __debug__:raise SystemExit("请使用普通 Python，不使用 -O")
HERE=Path(__file__).resolve().parent
if HERE.name=='build': HERE=HERE.parent/'交付'/'核对数据'
sys.path.insert(0,str(HERE))
from verify_scope import unpack,external,rows_by_kind,PCB
from scope_compare import read_export,digest,changed_keys
PROJ='a4b16487bf9f45ee9432eb75375280d4'
PAGES={'io':'432d64cc00b9a43e','bus':'31f5d04248f75875'}
LOCKED="J1 J2 J7 U9 U2 U3 U1 C1 R1 R2 R3 R4 R7 R17 R18 J6 SW1 CN15 CN16 U7".split()
release=HERE.parent/'MaixCAM_Pro_分路供电_未布线.epro2'
def load(name):
 b=(HERE/name).read_bytes()
 return json.loads(b.decode('utf-16'if b[:2]==b'\xff\xfe'else'utf-8-sig'))
def equal(a,b,tol=1e-5):return abs(a-b)<=tol
def xy(x,y):return round(x,5),round(y,5)
def trans(c,x,y):
 # EPRU stores y downward. Rotation is applied before horizontal mirroring in page space.
 r=math.radians(c['rotation']);a=x*math.cos(r)+y*math.sin(r);b=x*math.sin(r)-y*math.cos(r)
 return xy(c['x']+(-a if c.get('isMirror')else a),-c['y']+b)
def attrs(rows):
 a=defaultdict(dict)
 for m in rows['ATTR'].values():a[m['parentId']][m['key']]=m['value']
 return a
def on(p,s,t):
 return (p[0]-s[0])*(t[1]-s[1])==(p[1]-s[1])*(t[0]-s[0])and all(min(u,v)<=q<=max(u,v)for q,u,v in zip(p,s,t))
def rederive(docs,tag,k):
 uid=PAGES[tag];z=rows_by_kind(docs[uid]); fields=attrs(z)
 snap=load('end-io-list.json'if tag=='io'else'postbus-bus-list.json')
 assert snap['ok'] and snap['context']['documentUuid']==uid and snap['context']['projectUuid']==PROJ
 live=snap['result']
 assert set(z['COMPONENT'])=={m['primitiveId']for m in live['components']}
 segments=[(m['lineGroup'],xy(m['startX'],-m['startY']),xy(m['endX'],-m['endY']))for m in z['LINE'].values()]
 canon=lambda a,b:tuple(sorted((a,b)))
 assert Counter((i,canon(a,b))for i,a,b in segments)==Counter((w['primitiveId'],canon(xy(w['x0'],w['y0']),xy(w['x1'],w['y1'])))for w in live['wires'])
 assert {gid for gid,a,b in segments}==set(z['WIRE'])
 pins={};ports={};names=defaultdict(set);qparts={};marker=defaultdict(list)
 for item in live['components']:
  pid=item['primitiveId'];body=z['COMPONENT'][pid];tags=fields[pid]
  assert xy(body['x'],-body['y'])==xy(item['x'],item['y'])
  if item['componentType']=='sheet':continue
  if item['componentType']in ['netflag','netport']:
   net=tags.get('Global Net Name') or tags['Name'];pos=trans(body,0,0);assert net==item['net']
   assert pos==xy(item['pins'][0]['x'],item['pins'][0]['y'])
   assert pos not in ports
   ports[pos]=net;names[pos].add(net);marker[pos].append('port '+net);continue
  assert item['componentType']=='part'
  ref=tags['Designator'];qparts[ref]=(body,tags);assert ref==item['designator']
  symbol=rows_by_kind(docs[tags['Symbol']]);fields2=attrs(symbol)
  assert len(symbol['PIN'])==len(item['pins'])
  for pkey,p in symbol['PIN'].items():
   full=pid+'-'+pkey; num=fields2[pkey]['Pin Number']
   pos=trans(body,p['x'],p['y']);pin=next(t for t in item['pins']if t['primitiveId']==full)
   assert pos==xy(pin['x'],pin['y']) and num==pin['pinNumber'],(ref,num,pos,pin)
   nc=fields[full].get('NO_CONNECT')=='yes'; net=k[ref]['pinInfoMap'][num]['net']
   assert nc==pin['noConnected']==(not net) and pin['net']==net,(ref,num)
   assert (ref,num)not in pins
   pins[(ref,num)]=(pos,nc,net);marker[pos].append(ref+'.'+num)
 nodes={v for _,a,b in segments for v in (a,b)}|set(marker)
 parent={p:p for p in nodes};connections=defaultdict(set);members=defaultdict(set)
 def find(p):
  while parent[p]!=p:
   parent[p]=parent[parent[p]];p=parent[p]
  return p
 def join(s,t):
  parent[find(t)]=find(s);connections[s].add(t);connections[t].add(s)
 for i,a,b in segments:
  assert a!=b and (a[0]==b[0] or a[1]==b[1]),(i,a,b)
  if fields[i].get('NET'):names[a].add(fields[i]['NET'])
  ordered=sorted(v for v in nodes if on(v,a,b))
  for s,t in zip(ordered,ordered[1:]):join(s,t)
  members[i].update(ordered)
 # Midspan crossings without endpoints remain separate electrical lines.
 assert all(len({find(q)for q in qs})==1 for qs in members.values())
 groups=defaultdict(set);gnames=defaultdict(set)
 for v in nodes:
  groups[find(v)].add(v);gnames[find(v)].update(names[v])
 if any(len(s)>1 for s in gnames.values()):raise AssertionError({k:v for k,v in gnames.items()if len(v)>1})
 assert all(connections[v]and len(gnames[find(v)])==1 for v in ports)
 nc_pins=[]
 for (r,n),(v,nc,net)in pins.items():
  if nc:
   assert not connections[v]and not gnames[find(v)] and len(marker[v])==1,(r,n)
   nc_pins.append(r+'.'+n)
  else:assert connections[v]and gnames[find(v)]=={net},(r,n,v,net,gnames[find(v)])
 dangling=[v for v in nodes if len(connections[v])==1 and not marker[v]]
 assert not dangling,dangling
 assert all(any(marker[q]for q in vs)for vs in groups.values())
 assert len(z['RECT'])==len(z['TEXT'])==3
 for text in z['TEXT'].values():
  assert sum(rect['dotX1']<=text['x']<=rect['dotX2'] and min(rect['dotY1'],rect['dotY2'])<=text['y']<=max(rect['dotY1'],rect['dotY2']) for rect in z['RECT'].values())==1
 summary=dict(components=sorted(qparts),pins=len(pins),nc=sorted(nc_pins),wire_trees=len(members),segments=len(segments),ports=len(ports),isolated_wires=0,dangling_wires=0,shorts=0)
 return summary,dict(symbols=qparts,pins=pins,ports=ports,junctions=[v for v,n in connections.items() if len(n)>=3],segments=segments,wirefields={i:fields[i]for i in members},rows=z)
def crosscheck():
 n=load('sch-netlist.json');assert n['projectId']==PROJ
 k={t['props']['Designator']:t for t in n['components'].values()}
 assert len(k)==len(n['components'])==92
 before=read_export(HERE/'基准_修改前.epro2');after=read_export(release)
 a,b=before['docs'],after['docs'];x,base=unpack(before);z,current=unpack(after)
 assert set(a)<=set(b) and set(b)-set(a)=={'fcbd48de2a886de8'}
 changes={uid:(doc['kind'],doc['meta'].get('title'))for uid,doc in b.items()if a.get(uid,{}).get('sha256')!=doc['sha256']}
 assert set(changes)=={PCB,*PAGES.values(),'fcbd48de2a886de8'}and b['fcbd48de2a886de8']['kind']=='DEVICE'
 assert not set(changed_keys(before['project'],after['project']))-{'editorVersion'}
 assert len([d for d in b.values()if d['kind']=='PCB' and not d['deleted']])==3
 assert set(k)==set(current) and set(current)-set(base)=={'J3','J4','J5'}
 assert external(x)==external(z),'未预期的板外对象变动'
 plan=load('approved-pos.json');placed=load('placed.json');old=load('before.json')
 assert all(placed[f]==old[f]for f in ('copper','copperLayers','rules','routedLines','outline'))
 assert placed['copperLayers']==4 and placed['project']==PROJ
 assert all(not placed['copper'][f]for f in ('lines','arcs','vias','pours','poured'))
 def readparts(tag):
  f=load(tag+'-parts.json');assert f['ok'] and f['context']['documentUuid']==PCB and f['context']['projectUuid']==PROJ
  return {q['designator']:q for q in f['result']['components']}
 oldp,newp=readparts('before'),readparts('placed')
 assert oldp.keys()==base.keys() and newp.keys()==current.keys()
 moved=[];net_to_pins=defaultdict(set)
 for r,c in current.items():
  ob=newp[r];row=k[r];attr=row['props']; pm={i:t['net']for i,t in row['pinInfoMap'].items()}
  assert Counter((q['padNumber'],q.get('net',''))for q in ob['pads'])==Counter(c['pads']),r
  assert dict(c['pads'])==pm and all(pm[pin]==net for pin,net in c['pads']),r
  assert c['uid']==ob['uniqueId']==attr['Unique ID']and c['pid']==ob['primitiveId']
  assert c['device']==attr['Device']and c['footprint']==attr['Footprint']
  assert ob['addIntoBom']==(attr['Add into BOM']=='yes')
  for i,v in pm.items():net_to_pins[v].add(r+'.'+i)
  px,py,an,side=c['position'];assert abs(px-ob['x'])<.0001 and abs(py-ob['y'])<.0001 and equal((an-ob['rotation']+180)%360,180) and side==ob['layer']
  if r in plan:
   xx,yy,angle,layer=plan[r];assert equal(px*.0254,xx,.00001)and equal(py*.0254,yy,.00001)and equal((angle-an+180)%360,180)and layer==side
  if r in base:
   for name in ('pid','uid','footprint','device','pad_definition','pad_geometry'):assert base[r][name]==c[name],(r,name)
   assert oldp[r]['locked']==ob['locked']
   if base[r]['position']!=c['position']:moved.append(r)
   if r not in plan:assert r not in moved
   if r in LOCKED:
    fixedpad=lambda q:[(w['padNumber'],w['x'],w['y'],w['layer'],w['shape']) for w in q['pads']]
    assert fixedpad(oldp[r])==fixedpad(ob)and ob['bbox']==oldp[r]['bbox']
  else:
   assert side==1 and not ob['addIntoBom']and attr['Manufacturer Part']=='EZD_W16_P44'
   copper=rows_by_kind(b[c['footprint']])['PAD'];pad1,pad2=sorted(copper.values(),key=lambda q:q['num'])
   assert all(q['layerId']==1 and q['hole'] is None and q['defaultPad']['padType']=='RECT'and equal(q['defaultPad']['width']*.0254,3.10,.00002)and equal(q['defaultPad']['height']*.0254,4.00,.00002)for q in [pad1,pad2])
   assert equal((pad2['centerX']-pad1['centerX'])*.0254,4.4,.00025)
   v,w=sorted(ob['pads'],key=lambda q:q['padNumber']);assert v['y']>w['y']and v['x']==w['x']and w['net']=='GND'
 assert set(moved)==set(plan)&set(base)and not set(moved)&set(LOCKED)
 assert len(moved)==13 and len(plan)==16
 io={'J1':['','MAIX_SERVO_DIR_N','MAIX_UART1_TX','MAIX_UART1_RX','','','GND','GND'],
 'J2':['TOF_A27','TOF_SPI4_CS','TOF_A15','TOF_SPI4_MOSI','H3_A17_RX0','TOF_SPI4_MISO','H3_A16_TX0','TOF_SPI4_SCK','GND','GND','MAIX_3V3','MAIX_3V3']}
 order=[11,12,9,10,7,8,5,6,3,4,1,2];io['J7']=[io['J2'][i-1]for i in order]
 io['U1']=['TX_EN_N','SERVO_TX','SERVO_RX','GND','SERVO_IO','SERVO_IO','TX_EN_N','MAIX_3V3']
 for idx,(servo,leg)in enumerate(zip(['U9','U2','U3'],['LEFT','RIGHT','HEAD'])):
  j,r,l,u=f'J{idx+3}',f'R{idx+27}',f'L{idx+1}',f'U{idx+4}'
  vout='+7V4_'+leg;io[servo]=['DATA','','GND'];io[j]=[vout,'GND']
  assert net_to_pins[vout]=={j+'.1',r+'.2',u+'.18'}|({'C2.1'}if not idx else set())
  assert {r+'.1',l+'.2',u+'.17'}<=net_to_pins['CSP_'+leg]
  assert k[u]['props']['Manufacturer Part']=='NDP23A5QB'
  assert k[f'R{9+3*idx}']['props']['Value']=='63.4kΩ'and k[f'R{10+3*idx}']['props']['Value']=='9.53kΩ'and k[f'RP{idx+1}']['props']['Value']=='1kΩ'
 for r,order0 in io.items():assert dict(current[r]['pads'])=={str(i):v for i,v in enumerate(order0,1)},r
 for i,j in enumerate(order,1):
  net=io['J2'][i-1];assert io['J7'][j-1]==net
  if i<=8:assert net_to_pins[net]=={f'J2.{i}',f'J7.{j}'}
 assert 'MAIX_SERVO_DIR'not in net_to_pins
 assert net_to_pins['MAIX_SERVO_DIR_N']=={'R1.2','R2.2','J1.2'}and net_to_pins['TX_EN_N']=={'R1.1','U1.1','U1.7'}
 assert net_to_pins['MAIX_UART1_TX']=={'J1.3','R4.2'}and net_to_pins['MAIX_UART1_RX']=={'J1.4','R3.1','R18.2'}
 assert net_to_pins['DATA']=={'U2.1','U3.1','U9.1','R7.2'}
 assert dict(current['R2']['pads'])['1']=='MAIX_3V3' and k['R2']['props']['Value']=='10kΩ'
 graphs={tag:rederive(b,tag,k)[0] for tag in PAGES}
 dr=load('placed-drc.json');counts=dict(Counter(m['rule']for m in dr['violations']))
 assert counts==dr['counts']=={'Connection Error':dr['total']} and dr['total']==264 and not dr['passed']
 schdr=load('postbus-bus-drc.json')['result']
 assert schdr['summary']['total']==1 and schdr['violations'][0]['rule']=='ATTRMATCHCODE'
 assert all(v['sheet']=='1f1beee7d10234d3'for v in schdr['violations'][0]['raw']['primitives'])
 out=dict(archive_sha256=after['sha256'],project=PROJ,changes=changes,sheets=graphs,pcb_components=len(current),pads=sum(len(v['pads'])for v in current.values()),logical_pins=sum(len(v['pinInfoMap'])for v in k.values()),nets=len(set(net_to_pins)-{''}),changed_positions=sorted(moved),fixed=len(LOCKED),fixed_physical_pads=sum(len(current[r]['pads'])for r in LOCKED),unchanged_pcb_groups={k:len(v)for k,v in external(z).items()},connection_drc=counts,sch_drc=schdr['summary'],hardware_accepted=False)
 assert (out['pads'],out['logical_pins'],out['nets'])==(302,293,54)
 return out
if __name__=='__main__':
 data=crosscheck()
 if '--json'in sys.argv:print(json.dumps(data,ensure_ascii=False,indent=2))
 else:
  for k,v in data['sheets'].items():print(k,v['pins'],'pin(s),',v['segments'],'segments, NC',v['nc'])
  print('MATCH',data['pcb_components'],'parts,',data['pads'],'pads,',data['nets'],'nets,',len(data['changed_positions']),'moved,',data['fixed_physical_pads'],'fixed pads')
  print('PCB unrouted:',data['connection_drc'],'Schematic:',data['sch_drc'])
  print('Offline consistency only. No hardware acceptance. No new silk applied.')
