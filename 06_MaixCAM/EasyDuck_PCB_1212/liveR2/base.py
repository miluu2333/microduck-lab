import sys,json,collections,zipfile,glob,os
from pathlib import Path
def get(path):
 src=Path('../read.py').read_text(encoding='utf-8-sig').split('if __name__')[0].replace("sorted(glob.glob('*.epro2'))[-1]",'path');env={'path':path};exec(src,env);return env['docs']
def at(t):
 a=collections.defaultdict(dict)
 for i,d in t['ATTR'].items():a[d['parentId']][d['key']]=d['value']
 return a
head='a36eb9afa6a79e0a';left='16beb76fd48a74ce';right='4700b65b0f49c798';aux='1f1beee7d10234d3';ttl='31f5d04248f75875';pcb='23c5256d99aa8861';h2='432d64cc00b9a43e';pages=[head,left,right,aux,ttl,h2,pcb];docs=get('before.epro2')
if __name__=='__main__':
 old=get(glob.glob('../2026*.epro2')[0]);
 for u in pages:
  t=docs[u];print(u,[(k,len(old[u][k]),len(t[k]))for k in t if t[k]!=old[u][k]],'refs',[(v['Designator'],v.get('Value'))for v in at(t).values() if v.get('Designator') and u in [head,aux,ttl]])
 for c in json.load(open('head.json',encoding='utf-8-sig'))['result']['components']:
  if c.get('designator') in ['U6','R14']:print(c['designator'],c['primitiveId'],c['pins'][-1],c['pins'][0]);
 print([v for v in docs[head]['LINE'].values() if v['startY']==-500 or v['endY']==-500]);print(list(at(docs[head]).values())[1].keys());
