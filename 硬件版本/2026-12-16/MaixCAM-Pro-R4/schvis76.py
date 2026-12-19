from no_lands import *
def sel():
 docs=read_export('final.epro2')['docs']
 out={}
 for k in ['a','b','bus']:
  r=docs[pages[k]]['rows'];s=read('bare76-bus-list.json' if k=='bus'else 'out-'+k+'-list.json')['result']
  stamp=next(v['primitiveId']for v in s['components']if v['componentType']=='sheet')
  lines=set(v['primitiveId']for v in s['wires'])
  ids={json.loads(key)[1]for key in r if json.loads(key)[0]=='WIRE'}
  assert lines==ids or (not lines and k=="b")
  out[k]=[json.loads(key)[1]for key in r if json.loads(key)[0]in ('COMPONENT','RECT','WIRE','TEXT') and json.loads(key)[1]!=stamp]
  print(k,stamp,len(out[k]),len(lines))
 save('id-map.json',out)
if __name__=='__main__':sel()

def live(k):
 r=read('review-'+k+'-list.json');z=r['result']
 assert r['context']['documentUuid']==pages[k] and r['context']['projectUuid']==p
 ids=read('id-map.json')[k];assert len(ids)>38
 print('page',k,len(z['components']),len(z['wires']))
 assert set(x['primitiveId']for x in z['components']if x['componentType']!='sheet')<=set(ids)
 allw=set(x['primitiveId']for x in z['wires'])
 assert allw and allw<=set(ids)
 ref={q['designator']:q for q in z['components']if q.get('designator')}
 assert len(ref)==len(set(groupby(k))&set(n76))+sum(1 for x,y in added.items() if y in groupby(k))
 for name,q in ref.items():
  assert {m['pinNumber']for m in q['pins']}==set(n76[name]) and q['uniqueId']==keepid(name),name
  for w in q['pins']:
   if w['net'] is not None:assert w['net']==n76[name][w['pinNumber']],name
 print('matched pin numbers',len(ref),'nulls require official enet',sum(z.get('net') is None for c in ref.values()for z in c['pins']))

