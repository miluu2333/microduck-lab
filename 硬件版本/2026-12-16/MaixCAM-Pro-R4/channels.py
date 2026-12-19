from match_local import *
def channel_delta(tag):
 t=parts(tag+'-parts.json');dt=read_export(tag+'.epro2')['docs'][pcb]['rows'];e=nets('bare76-net.json')[0]
 ref={r:v['props'] for r,v in e.items()}
 dic={json.loads(k)[1]:v for k,v in dt.items()if json.loads(k)[0]=='COMPONENT'}
 delta={}
 for r,c in t.items():
  curr=dic[c['primitiveId']]['attrs']
  assert curr['Unique ID']==ref[r]['Unique ID']
  if curr.get('Channel ID')!=ref[r]['Channel ID']:delta[r]=[curr.get('Channel ID'),ref[r]['Channel ID']]
 return delta
def patch(src,dest,only=False):
 t=parts(src+'-parts.json');finalid(src)
 delta=channel_delta(src);print('delta',delta)
 steps=[]
 for r,(old,new)in delta.items():
  assert not old and new.startswith('$')
  if only and r!='C40':continue
  c=t[r]
  # Device-defined fields are inherited. Preserve all existing component-level properties used by the BOM.
  vals=dict(designator=r,name=c['name'],uniqueId=keepid(r),supplierId=c['supplierId'],manufacturerId=c['manufacturerId'],addIntoBom=c['addIntoBom'],otherProperty={'Channel ID':new})
  steps.append(mod(c,'channel'+r,**vals))
 book(dest,steps);usebase(dest,src+'-parts.json')
def showdelta(fr,to):
 def rows(fn):
  x=read_export(fn+'.epro2')['docs'][pcb]['rows']
  return {k:v for k,v in x.items()if json.loads(k)[0] in ('COMPONENT','ATTR','PAD_NET','STRING','NET')}
 a,b=rows(fr),rows(to);changes={k for k in set(a)|set(b) if a.get(k)!=b.get(k)}
 print('changes',len(changes),collections.Counter(json.loads(k)[0] for k in changes))
 for k in list(changes)[:5]:
  p=a.get(k,{});q=b.get(k,{})
  print(k,{j:str((p.get(j),q.get(j)))[:380]for j in set(p)|set(q)if p.get(j)!=q.get(j)}.__str__()[:430])
 print('bad',channel_delta(to))
if __name__=='__main__':patch('sameid','channel-test',True)
