from no_lands import *
def review_stage(tag,dest):
 base=parts(tag+'-parts.json')
 w=read(dest+'/components.json')['components']
 assert len(base)==len(w)==76
 for v in w:
  r=v['designator'];c=base[r]
  assert row(v)==row(c)and uid(v)==uid(c)and v['primitiveId']==c['primitiveId']and v['locked']==c['locked'],r
 stats=read(dest+'/stage.json');dr=read(dest+'/drc.json')
 assert stats['fitMode']=='board' and stats['captureKind']=='board-fitted-viewport-png' and not stats['blank'] and not stats['objectLevelExport']
 assert stats['fitApi']=='eda.pcb_Document.zoomToBoardOutline'
 assert stats['sha256']==hashlib.sha256(Path(dest+'/snapshot.png').read_bytes()).hexdigest()
 if dr.get('binding'):assert dr['binding']['pcbUuid']==pcb
 assert len(dr['violations'])==1 and dr['violations'][0]['name']=='Connection Error'
 assert {q['net']for q in read(dest+'/nets.json')['nets']}=={q for v in n76.values()for q in v.values()if q}
 print(tag,dest,len(w),dr['violations'][0]['name'],dr['violations'][0]['count'],stats['sha256'][:12])
if __name__=='__main__':review_stage(*sys.argv[1:])
