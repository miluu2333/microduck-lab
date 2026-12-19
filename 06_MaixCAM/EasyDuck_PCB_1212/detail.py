from read import *
def attrs(a):
 r=collections.defaultdict(dict)
 for e in a['ATTR'].values():r[e['parentId']][e['key']]=e['value']
 return r
def mm(n):return round(n*.0254,2)
a,b=[docs[u] for u in types['PCB']];att=attrs(a);nets=collections.defaultdict(dict)
for i,d in a['PAD_NET'].items():
 _,pid,pin,_=json.loads(i);nets[att[pid]['Designator']][pin]=d['padNet']
if __name__=='__main__':
 for doc in (a,b):
  print('POLY',[(v['layerId'],str(v['path'])[:330]) for v in doc['POLY'].values()]);print('FILL',[v['path'][0][:5] for v in doc['FILL'].values()]);print('STRING',[(v.get('text'),mm(v['x']),mm(v['y'])) for v in doc['STRING'].values()])
 for i,d in a['COMPONENT'].items():
  ref=att[i]['Designator']; print(ref,json.loads(d['attrs'].get('DeviceName','{}')).get('name'),mm(d['x']),mm(d['y']),d['angle'],d['layerId'],list(nets[ref].values()) if len(nets[ref])<6 else nets[ref])
 for u in types['SCH_PAGE'][:6]:
  t=docs[u];print(t['META'],[str(v.get('value',v.get('text')))[:280] for v in t['TEXT'].values()][:10])
