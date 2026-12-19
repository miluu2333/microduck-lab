from no_lands import *
from stage76 import review_stage
from silk_finish import hidden,final_checks
import shutil, re
out=root/'交付';evidence=out/'核对记录';circuits=out/'原理图'
for k in (out,evidence,circuits,root/'tmp/pdfs'):k.mkdir(exist_ok=True,parents=True)
hashfile=lambda q:hashlib.sha256(Path(q).read_bytes()).hexdigest()
def nat(x):return re.sub('[0-9]+',lambda n:n[0].zfill(5),x)
def rows(n,s):return {k:v for k,v in s.items()if json.loads(k)[0]==n}
def cu(a,b):
 aa=a[pcb]['rows'];bb=b[pcb]['rows']
 equal=['LINE','VIA','ARC','POLY','REGION','FILL','POURED','RULE','LAYER_PHYS']
 for k in equal:assert rows(k,aa)==rows(k,bb),k
 test=[]
 ids={m["primitiveId"] for k,c in parts("final-parts.json").items() if k in {"U2","U3","U9"} for m in c["pads"] if m["net"]=="DATA"}
 for k,v in rows('TEARDROP',bb).items():
  if k in aa:assert aa[k]==v;continue
  assert v['netName']=='DATA' and v['layerId']==1
  r=next(j for j in rows('TEARDROP',aa).values()if v['refs'][0]==j['refs'][0])
  assert len(r['path'])==len(v['path'])
  ar=[i+1 for i,n in enumerate(r['path'])if n=='ARC']
  d=max(abs(m-n)if type(m)!=str else 0 if m==n else 999 for i,(m,n) in enumerate(zip(r['path'],v['path'])) if i not in ar)
  ad=max(abs(r['path'][i]-v['path'][i]) for i in ar)
  assert d<=.041 and ad<.0005
  test.append(dict(id=json.loads(k)[1],sameTrack=v['refs'][0],reference=v['refs'][1],currentPad=v['refs'][1]in ids,pathDeltaMm=round(d*u,7),angleDeltaDeg=round(ad,7)))
 assert len(test)==6 and set(rows('TEARDROP',aa))<=set(bb)
 assert len(set(q['sameTrack']for q in test))==3
 assert {q['reference']for q in test if q['currentPad']}==ids and len(ids)==3
 assert all(q['pathDeltaMm']<.000002 for q in test if q['currentPad'])
 assert all(sum(q['currentPad']for q in test if q['sameTrack']==track)==1 for track in {q['sameTrack']for q in test})
 return dict(immutable={k:len(rows(k,aa))for k in equal},teardropExtra=test)
def protect(v):
 s=str(v)
 return "'"+s if s.startswith(('=','-','@'))else s
def writecsv(fn,records):
 with open(fn,'w',encoding='utf-8-sig',newline='')as f:csv.writer(f).writerows(records)
def prepare():
 paths=['before','round1','final']
 for k in paths:
  z=read('backup.json'if k=='before'else k+'-export.json')['result'];assert z['zipIntegrityVerified']and z['sha256']==hashfile(k+'.epro2')and z['uuid']==p
  with zipfile.ZipFile(k+'.epro2')as q:assert q.testzip()is None
 view,first,last=[read_export(k+'.epro2')['docs']for k in paths]
 assert set(view)==set(first)==set(last)
 assert all(first[k]['sha256']==last[k]['sha256'] for k in last)
 change={k:[view[k]['kind'],view[k]['meta']['title'],last[k]['meta']['title'],last[k]['deleted']]for k in last if last[k]['sha256']!=view[k]['sha256']}
 assert set(change)=={pcb,pages['a'],pages['b'],pages['bus'],pages['c']}
 assert last[pages['c']]['deleted']and all(last[pages[k]]['meta']['schematic']==fifth for k in pages)
 assert {k for k,s in last.items() if s['kind']=='PCB' and not s['deleted']}=={'23c5256d99aa8861','84cc7b8d57804511','5b0bd55da425997cee091023974c7bb4','506e6d29d9f923cd'}
 copper=cu(view,last)
 for k,stage in [('round1','A1'),('final','A2')]:
  review_stage(k,stage)
  assert not hidden(k)
 d=read('final.json');q=read('round1.json')
 assert d['semanticSha256']==q['semanticSha256']==read('last.json')['semanticSha256']
 assert d['capturedAt']>q['capturedAt']
 assert read('final-reload.json')['saved']and read('final-reload.json')['reloaded']==pcb
 t=parts('final-parts.json')
 assert sig(t)==sig(parts('round1-parts.json'))==sig(parts('last-parts.json'))
 fixed_ok(t);assert no_copper_change(d)
 assert set(t)==set(n76) and set(n0)-set(t)==remove|gone and not set(t)&(remove|gone)
 assert len(t)==76 and not any(m['manufacturerId']=='EZD_W16_P44' for m in t.values())
 assert len({r['net']for c in t.values()for r in c['pads']if r['net']})==44
 assert len(d['copper']['lines'])==75 and len(d['copper']['vias'])==1
 assert d['copper']['pours']==[]and d['copper']['arcs']==[]
 assert all(only_nets(c,n76[r])and uid(c)==keepid(r)for r,c in t.items())
 assert sum(len(c['pads'])for c in t.values())==245
 assert read('final-drc.json')['counts']=={'Connection Error':194}
 checks={}
 for k in ['bus','a','b']:
  f='review-'+k+'-';verify76(f+'net.json')
  check=read(f+'read.json')['result']['check'];dr=read(f+'drc.json')['result'];lint=read(f+'layout-lint.json')
  assert check['passed']and check['summary']['total']==0 and lint['ok']and dr['passed']and read(f+'bridge-check.json')['result']['passed']
  assert all(w['rule']=='ATTRMATCHCODE'for w in dr['violations'])
  checks[k]=dict(summary=check['summary'],drc=dr['summary'],warning='ATTRMATCHCODE',layout=lint['summary'])
  source=Path('circuit-'+k+'.svg');svg=source.read_text('utf-8')
  assert '<script' not in svg and '泰山派' not in svg and 'J3 'not in svg
  shutil.copyfile(source,circuits/({'a':'01-A路稳压','b':'02-B路稳压','bus':'03-舵机接口'}[k]+'.svg'))
 for o in ('U9','U2','U3'):assert n76[o]=={'1':'DATA','2':net,'3':'GND'}
 for v,l,shunt,sw in (('U4','L1','R27','LEFT'),('U5','L2','R28','RIGHT')):
  assert all(n76[v][str(i)]=='SW_'+sw for i in [12,13,14,23])
  assert n76[l]['1']=='SW_'+sw and n76[l]['2']==n76[shunt]['1']==n76[v]['17']=='CSP_'+sw
  assert n76[v]['18']==n76[shunt]['2']==net
 assert n76['C2']=={'1':net,'2':'GND'}
 assert all(n76['J7'][str(i)]==n76['J2'][str(13-(i-1 if i%2==0 else i+1))]for i in range(1,13))
 assert {r for r,v in n76.items() if net in v.values()}==set('C2 U2 U3 U9 U4 U5 R27 R28'.split())
 assert n76['J1']==n0['J1']and n76['J2']==n0['J2']and n76['J7']==n0['J7']
 for r in ('J1','J2','J7','U9','U2','U3'):assert exact_pad(t[r])==exact_pad(a[r])
 for ver in ('60173','60174'):
  st=read('mainboard-'+ver+'.json')
  assert st['sha']==hashfile(r2/'io'/st['source'])
  assert not any(v['overlap_mm3'] for v in st['variants']['stack']['results'].values())
 assert read('fit76-input.json')['sha']==hashfile('draftqa-parts.json')
 assert sig(parts('draftqa-parts.json'))==sig(t)
 assert not any(c['commonVolume']for c in read('support76.json')['check'].values())
 print('Unchanged board count 3. Verified',len(last),'documents, scope',list(change.values()))
 detail=dict(project=p,board='MaixCAM Pro 扩展板',pcb=pcb,schematic=fifth,source={n:hashfile(n+'.epro2')for n in paths},docs=len(last),modified=change,copper=copper,checks=checks,networkCount=44,logicCount=239,padCount=245,fixed=sorted(fixed),removed=sorted(gone|remove),new=sorted(added),padmap=n76,snapshots=[dict(tag=g,at=read(q+'.json')['capturedAt'],digest=read(q+'.json')['semanticSha256'],**read(g+'/stage.json'))for g,q in [('A1','round1'),('A2','final')]],attributeView='unsupported, not hidden',recheckedAfter='Label cleared from the fuse symbol. Two new passes made after changes.')
 save(evidence/'scope.json',detail)
 report=[['位号','制造商料号','立创编号','标称值','封装','安装面','锚点 X (mm)','锚点 Y (mm)','旋转 (°)','固定位置','关联 ID']]
 ref=[['器件','引脚','网络名','物理中心 X (mm)','物理中心 Y (mm)','焊盘层','用途']]
 tags={'U9':'左腿','U2':'右腿','U3':'头颈','J1':'H2 舵机串口','J2':'H3 主板','J7':'ToF','J6':'3S 电池','CN15':'风扇 5 V','CN16':'系统 5 V'}
 for r in sorted(t,key=nat):
  c=t[r];b=bom[r]
  report.append([r,b['Manufacturer Part'],b['Supplier Part'],b.get('Value',''),b['FootprintName'],'顶'if c['layer']==1 else'底',f"{c['x']*u:.5f}",f"{c['y']*u:.5f}",ang(c['rotation']),'是'if r in fixed else'否',uid(c)])
  for m in sorted(c['pads'],key=lambda m:int(m['padNumber'])):
   ref.append([r,m['padNumber'],m['net'] or 'NC',f"{m['x']*u:.5f}",f"{m['y']*u:.5f}",{1:'顶',2:'底',12:'通孔'}.get(m['layer'],m['layer']),tags.get(r,'')])
 writecsv(evidence/'器件位置与选型.csv',report)
 writecsv(evidence/'焊盘与网络.csv',ref)
 for f in ('final-drc.json','final-check.json','final-model-flags.json','mainboard-60173.json','mainboard-60174.json','support76.json','fit76-input.json','review-bus-drc.json'):
  shutil.copyfile(f,evidence/f)
 for v in ('A1','A2'):
  (evidence/v).mkdir(exist_ok=True)
  for f in ('stage.json','snapshot.png','nets.json','tracks.json','vias.json','pours.json','drc.json','components.json'):
   shutil.copyfile(v+'/'+f,evidence/v/f)
 assert final_checks('final')==([],[])
 final_file=out/'MaixCAM_Pro_R4.epro2'
 shutil.copyfile('final.epro2',final_file)
 assert hashfile(final_file)==detail['source']['final']
 print('Complete:',final_file,hashfile(final_file)[:14])
if __name__=='__main__':prepare()

