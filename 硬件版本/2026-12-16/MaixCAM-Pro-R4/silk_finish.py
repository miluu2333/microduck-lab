from letters76 import *
def correct():
 arr=init('labeled');early=parse('horizontal')
 pos=read('silk-desired.json');pos['C1']=[19.527,11.777]
 assert not audit(early,pos,verbose=True)
 steps=[]
 for r in ['C1','C18']:
  assert arr[r].id==early[r].id and arr[r].own==r
  s=early[r].step(*pos[r]);s['payload']['rotation']=0;steps.append(s)
 book('level76',steps);usebase('level76','labeled-parts.json')
 save('silk-desired.json',pos)
def hidden(tag):
 d=read_export(tag+'.epro2')['docs'];comp=parts(tag+'-parts.json');t={v['primitiveId']:r for r,v in comp.items()}
 s={v['ID']:v for v in read(tag+'.json')['silk']}
 fs=[v for v in read(tag+'-check.json')['findings'] if v['type']=='silk-over-pad']
 visible=[];out=[]
 for v in fs:
  id=v['primitives'][0];m=s[id];ref=t.get(m['CompID']);key=m['Key']
  if not ref or m['BBox']!=None:
   visible.append((m['Text'],v['designator'],v['message'][:55]));continue
  doc=bom[ref]['Footprint']
  fid=id[len(m['CompID']):]
  attr=d[doc]['rows'].get(json.dumps(['ATTR',fid],separators=(',',':')))
  if not attr:attr=d[pcb]['rows'].get(json.dumps(['ATTR',id],separators=(',',':')))
  if not attr or attr['key']!=key or attr['keyVisible']or attr['valueVisible']or key not in ('3D Model','3D Model Title'):
   visible.append((id,ref,key,str(attr)[:75]));continue
  out.append(dict(ref=ref,footprint=doc,key=key,fieldId=fid,keyVisible=attr['keyVisible'],valueVisible=attr['valueVisible'],affected=v['designator']))
 print('3D fields invisible',len(out),'other flags',len(visible),visible[:4])
 save(tag+'-model-flags.json',out)
 return visible
if __name__=='__main__':correct()
