from checkpic import *
def compare(name):
 a=archive('entry');b=archive(name)
 changed=[k for k,v in a.items()if k not in b or b[k]['sha256']!=v['sha256']]
 added=Counter(v['kind']for k,v in b.items()if k not in a)
 print('diff',[(k,a[k]['kind'],a[k].get('meta',{}).get('title'))for k in changed][:10],added)
 assert set(changed)=={pages['a'],pages['b']} and a[pcb]['rows']==b[pcb]['rows']
 assert all(any(t in k for t in ('DEVICE','SYMBOL','FOOTPRINT','MODEL','BLOB','LIB'))for k in added)
 return dict(originalDocuments=len(a),changed=changed,newLibraryObjects=dict(added),pcbUnchanged=True)
def package():
 d=compare('done')
 verify('neatB-net.json')
 t=nlist('neatB-net.json');assert len(t)==66
 assert sum(1 for r in t if re.fullmatch('C[0-9]+',r))==23
 d['componentCount']=len(t);d['pinCount']=sum(len(v)for v in pd(t).values())
 dst=here/'交付';dst.mkdir(exist_ok=True)
 out=dst/'MaixCAM_Pro_R6.epro2'
 shutil.copyfile('done.epro2',out)
 assert sha(out)==sha('done.epro2')
 d['sha256']=sha(out)
 rows=[]
 for n,p in enumerate('ab'):
  tag='neat'+p.upper()
  def get(k):return read(tag+'-'+p+'-'+k+'.json')
  u=items(tag,p)['U'+str(4+n)]
  assert all(x['noConnected']for x in u['pins']if x['pinNumber'] in ('19','20'))
  assert get('read')['result']['check']['summary']['total']==0 and get('bridge-check')['result']['passed']and get('layout-lint')['ok']
  dr=get('drc')['result'];assert dr['passed']and dr['summary']['error']==0
  d[p]=dict(geometry=get('read')['result']['check']['summary'],bridge=get('bridge-check')['result']['summary'],layout=get('layout-lint')['summary'],drc=dr['summary'],rules=[v['rule']for v in dr['violations']])
  for r,num in new[p].items():
   c=items(tag,p)[r];v=spec(num);assert c['supplierId']==num and c['otherProperty']['Value']==v['val'] and c['footprint']['name']==v['footprint']
   rows.append([p.upper(),r,before[r]['props']['Manufacturer Part'],v['mpn'],v['val'],v['footprint'],num])
  for r in gone[p]:rows.append([p.upper(),r,before[r]['props']['Manufacturer Part'],'移除','','',''])
  shutil.copyfile('neat-'+p+'.png',dst/(p.upper()+'路原理图.png'))
 with (dst/'器件变更.csv').open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.writer(f);w.writerow(['通道','位号','原型号','现型号','参数','封装','立创编号']);w.writerows(rows)
 save(dst/'核对结果.json',d)
 print('OK',d['pinCount'],sha(out))
if __name__=='__main__':package()
