import json,zipfile,glob,collections
z=zipfile.ZipFile(sorted(glob.glob('*.epro2'))[-1]); docs={}; types=collections.defaultdict(list)
for l in z.read(z.namelist()[-1]).decode().strip().rstrip('|').split('|\n'):
 if not l or '||' not in l:continue
 head,data=l.split('||',1);h=json.loads(head);d=json.loads(data or 'null');t=h['type'];i=h.get('id');
 if t=='DOCHEAD': uid=d['uuid'];typ=d['docType']; types[typ].append(uid);docs[uid]=a=collections.defaultdict(dict)
 if d is None:a[t].pop(i,None)
 else:a[t][i]=d
if __name__=='__main__':
 print({k:len(v) for k,v in types.items()});print(z.read('project2.json').decode()[:500])
 for t in types:
  if t not in ('PCB','SCH_PAGE','SCH','BOARD','SCHEMATIC','SCHPAGE'):continue
  for u in types[t]:
   a=docs[u];print(t,u,str(a['META'])[:190],{k:len(v) for k,v in a.items() if len(v)>1})
   if t=='PCB':
    for k in ['COMPONENT','PAD_NET','POLY','FILL','HOLE','ATTR','LINE']:
     print(k,str(next(iter(a[k].items()),''))[:420])



