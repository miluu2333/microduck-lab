from no_lands import *
def analyze(name,fn='native-bom.json',s=None):
 docs=read_export(name+'.epro2')['docs'];d=docs[pcb]['rows']
 t=parts(s or name+'-parts.json')
 attrs=collections.defaultdict(dict)
 for k,v in d.items():
  if json.loads(k)[0]=='ATTR':attrs[v['parentId']][v['key']]=v['value']
 exp=read(fn)
 a={r:attrs[c['primitiveId']]for r,c in t.items()}
 delta={r:{k:(v.get(k,''),exp[r].get(k,''))for k in ['Designator','Device','Footprint','3D Model','3D Model Title','3D Model Transform','Name'] if v.get(k) and v[k]!=exp[r].get(k)} for r,v in a.items()if r in exp}
 print(name,'device mismatches',[(r,q)for r,q in delta.items() if q][:20])
 byid=lambda id:d[json.dumps(['COMPONENT',id],separators=(',',':'))]['attrs']
 b={r:byid(c['primitiveId']) for r,c in t.items()}
 for r in ('U9','C2','U4','R27','C17','C40'):
  if r in t:print(r,','.join(a[r]),str(b[r])[:165])
 return a,b
if __name__=='__main__':analyze('placed');analyze('before',s='parts.json')
