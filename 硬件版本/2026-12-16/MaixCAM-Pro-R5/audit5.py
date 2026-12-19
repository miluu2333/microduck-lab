from proof5 import *
from viaCheck import viaaudit
import shutil
out=root/'交付'
ev=out/'核对记录'
prior=R4/'交付/核对记录'
tag='final16'
def writecsv(file,header,rows):
 with (ev/file).open('w',newline='',encoding='utf-8-sig')as f:
  w=csv.writer(f); w.writerow(header); w.writerows(rows)
def audit():
 ssc=read(prior/'scope.json')
 sch=read(prior/'原理图网表.json')
 pinmap={r0:{p:rec['net']for p,rec in item['pinInfoMap'].items()}for r0,item in sch.items()}
 assert pinmap==ssc['padmap']and set(A)==set(pinmap)
 assert all(pinmap[own[k]][pads[k]['padNumber']]==names[k]for k in pads)
 assert set(k.removesuffix('b')for k in names)=={r1+'.'+pid for r1,rec in pinmap.items()for pid in rec}
 assert all(list(pinmap[x][str(i)] for i in (1,2,3))==['DATA',R,g]for x in ['U9','U2','U3'])
 assert not {'J3','J4','J5'}&set(A)
 assert set(nets[v])=={'J6.2','F1.1','F2.1','F4.1'}
 before=read_export('before.epro2')['docs']
 after=read_export(tag+'.epro2')['docs']
 assert set(before)==set(after)
 modified=[k for k,a1 in after.items()if a1['sha256']!=before[k]['sha256']]
 assert modified==[pcb]
 changes=Counter(json.loads(k)[0]for k,val in after[pcb]['rows'].items()if before[pcb]['rows'].get(k)!=val)
 removed=Counter(json.loads(k)[0]for k in before[pcb]['rows']if k not in after[pcb]['rows'])
 assert (set(changes)|set(removed))<={'VIA','POUR','POURED','FILL','TEARDROP','LINE'}
 assert kind('COMPONENT',before[pcb]['rows'])==kind('COMPONENT',after[pcb]['rows'])
 summary={'projectUuid':pr,'target':ssc['board'],'pcb':pcb,'documents':len(after),'documentsChanged':modified,'before':sha('before.epro2'),'after':sha(tag+'.epro2'),'objectTypesAddedOrUpdated':changes,'objectTypesRemoved':removed,'logicalPins':sum(map(len,pinmap.values())),'padShapes':len(pads),'noNetPins':len(nets['']),'unchanged':['components','nets','rules','9 original holes or slots','silk','board outline','regions','layer count','other documents'],'rounds':[]}
 final=read(tag+'.json')
 for t in ('first15','final16'):
  b1=read(t+'.json'); verify_doc(b1)
  assert b1['semanticSha256']==final['semanticSha256'] and b1['copper']==final['copper']
  b2=read_export(t+'.epro2')['docs'] if t!=tag else after
  assert set(b2)==set(after)and all(b2[k]['sha256']==after[k]['sha256']for k in after)
  assert read(t+'-save.json')['result']['saved']and read(t+'-reload.json')['reloaded']==pcb
  assert read(t+'-export.json')['result']['sha256']==sha(t+'.epro2')
  assert read(t+'-parts.json')['result']['components']==read('before-parts.json')['result']['components']
  assert read(t+'-drc.json')['passed']and read(t+'-drc.json')['total']==0
  stage=read(t+'-stage.json')
  assert stage['drcPassed'] and not stage['blank']and stage['sha256']==sha('review/'+t+'/snapshot.png')
  for name in ('layers','stack'):
   assert read(t+'-'+name+'.json')['result']['copperLayerCount']==4
  summary['rounds'].append(dict(tag=t,pcbSemantic=b1['semanticSha256'],docHash=b2[pcb]['sha256'],drc=0,render=stage['sha256'],timestamp=read(t+'-save.json')['createdAt']))
  for ending in ('-save','-reload','-export','-drc','-stage','-stack','-layers'):
   shutil.copy2(t+ending+'.json',ev)
  shutil.copy2('review/'+t+'/snapshot.png',ev/(t+'-viewport.png'))
 co=final['copper'];q=read(tag+'-check.json')
 assert q['summary']['errors']==0
 summary['extraCheck']=q['summary']
 summary['copper']={k:len(cu)for k,cu in co.items()if isinstance(cu,list)}
 summary['names']=Counter(vv['net']for vv in co['vias'])
 summary['types']=[(o['layerId'],o['layerName'])for o in kind('LAYER',after[pcb]['rows']).values()if o['use']and o['layerId']in layers]
 summary['pourNets']=[(qq['layer'],qq['net'],len(qq['fills']))for qq in co['poured']]
 extra_poured=[ref for ref in kind('POURED',after[pcb]['rows'])if json.loads(ref)[1] not in kind('POUR',after[pcb]['rows'])]
 assert all(kind('POURED',after[pcb]['rows'])[ref]==kind('POURED')[ref]for ref in extra_poured)
 summary['oldUnpairedPoured']=extra_poured
 old=read(prior/'final-model-flags.json')
 assert Counter(a['primitives'][0][16:]for a in q['findings']if a['type']=='silk-over-pad')==Counter(z['fieldId']for z in old)
 assert all(not a['keyVisible']and not a['valueVisible']for a in old)
 summary['hidden3dFlags']=len(old)
 print('summary',summary['logicalPins'],summary['padShapes'],len(after),modified,changes,removed)
 b=normalize(tag)
 allnets,sheets=proof(b,tag)
 assert all(n['pad_groups']==1 and n['regions']==1 for n in allnets)and len(allnets)==44
 kel=kcheck(b);assert all(z['sole_connection_to_power']and z['contact_count']>0 for z in kel.values())
 save(ev/'Kelvin.json',kel)
 con=via_contacts(b);assert all(len(ct['layers'])>=2 for ct in con.values());save(ev/'via-contacts.json',con)
 summary['viaLayers']=Counter(len(ct['layers'])for ct in con.values())
 via=viaaudit(tag,False); assert min(z['pad_to_ring_mm']for z in via)>0
 summary['minHoleToSMDorTHPad']=min(z['pad_to_hole_mm']for z in via)
 summary['minRingToSMDorTHPad']=min(z['pad_to_ring_mm']for z in via)
 summary['servoTx']=next(z for z in via if z['n']=='SERVO_TX'and z['y']>14)
 aud=normalize(tag,include_detached=True)
 summary['teardropsRaw']=len(kind('TEARDROP',after[pcb]['rows']))
 summary['teardropsStaleRefs']=len(b.detached)
 assert not aud.touch()
 gaps=distances(aud)
 assert gaps[0][0]>.15
 summary['minGapWithOldTears']=gaps[0]
 summary['minCopperEdge']=round(min(o['geom'].distance(board.boundary)for o in aud.obs),6)
 summary['minCopperCutouts']=round(min(o['geom'].distance(z)for o in aud.obs for z in holes),6)
 assert all(board.contains(o['geom'])for o in aud.obs)
 assert summary['minCopperCutouts']>.32 and summary['minCopperEdge']>.40
 writecsv('异网净距小于0.25mm.csv',['边界间距 mm','对象 A','对象 B','类型 A','类型 B'],gaps)
 writecsv('过孔连接.csv',['编号','网络','X mm','Y mm','孔径 mm','外径 mm','最近焊盘','钻孔边缘距焊盘 mm','铜环距焊盘 mm','实际连接层数','连接层编号','重叠提示','单层提示'],[[r1[k]for k in ['id','n','x','y','hole','od','nearest','pad_to_hole_mm','pad_to_ring_mm']]+[len(con[r1['id']]['layers']),'/'.join(str(i)for i in sorted(con[r1['id']]['layers'])),r1['advisory'],'是'if r1['id']in [o['primitives'][0]for o in q['findings']if o['type']=='single-layer-via']else '']for r1 in via])
 writecsv('逐网核对.csv',['网络','逻辑引脚','实际焊盘图形','过孔数','线段总长 mm（不含铜区）','钻孔后连通组数','顶面 mm²','内层1 mm²','内层2 mm²','底面 mm²','连接点'],[[z['net'],len(z['pins']),len(z['physicalPads']),z['vias'],z['length_mm'],z['regions'],*[z['area_mm2'][k]for k in layers],' '.join(z['pins'])]for z in allnets])
 writecsv('板级引脚核对.csv',['位号','引脚号','原理图网络','PCB 网络','X mm','Y mm','层','一致'],[[own[k],pads[k]['padNumber'],pinmap[own[k]][pads[k]['padNumber']],names[k],*map(lambda x:round(x,5),centers[k]),ly[k],'是']for k in sorted(pads)])
 writecsv('文档比对.csv',['UUID','类型','布线前内容 SHA256','交付内容 SHA256','变化'],[[k,vv['kind'],before[k]['sha256'],vv['sha256'],'仅布线'if k==pcb else '无']for k,vv in after.items()])
 writecsv('舵机母线横截面.csv',['接口','引脚','网络','板层','截面X mm','焊盘中心Y mm','此截面连续铜宽 mm'],[[ref0,ref0+'.2',R,la,6.16,round(centers[ref0+'.2'][1],5),round(max(o.length for o in sh.get_parts(sheets[R,la].intersection(LS([(6.16,centers[ref0+'.2'][1]-1.8),(6.16,centers[ref0+'.2'][1]+1.8)])))if o.distance(P(6.16,centers[ref0+'.2'][1]))<.01),5)] for ref0 in ['U9','U2','U3']for la in (1,16,2)])
 for z in ('before-drc.json',tag+'-check.json',tag+'-after-drill.json',tag+'-via-audit.json',tag+'.json','before.json',tag+'-parts.json',tag+'-health.json'):
  if z.endswith('-health.json'):continue
  shutil.copy2(z,ev)
 for z in ('final-model-flags.json','原理图网表.json','器件位置与选型.csv'):shutil.copy2(prior/z,ev)
 save(ev/'范围与结论.json',summary)
 print('success',str(summary['servoTx']),summary['minHoleToSMDorTHPad'])
if __name__=='__main__':audit()

