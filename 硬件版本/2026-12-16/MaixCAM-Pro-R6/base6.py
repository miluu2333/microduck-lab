import os,sys,json,zipfile,math,hashlib,shutil,csv,collections,itertools,re,copy
from pathlib import Path
from collections import Counter,defaultdict
here=Path(__file__).resolve().parent;R5=here.parent/'MaixCAM-Pro-R5';R4=here.parent/'MaixCAM-Pro-R4';R2=here.parent/'MaixCAM-Pro-R2'
sys.path.insert(0,str(R2/'交付/核对数据'))
from scope_compare import read_export
project='a4b16487bf9f45ee9432eb75375280d4';pcb='23c5256d99aa8861';schematic='e5cbce4be36ece02'
pages=dict(a='16beb76fd48a74ce',b='4700b65b0f49c798',bus='31f5d04248f75875',io='432d64cc00b9a43e',usb='1f1beee7d10234d3')
def read(n):return json.loads(Path(n).read_text('utf-8-sig'))
def save(n,d):Path(n).write_text(json.dumps(d,ensure_ascii=False,indent=1)+'\n','utf-8')
def sha(n):return hashlib.sha256(Path(n).read_bytes()).hexdigest()
def kind(t,rows):return {json.loads(k)[1]:v for k,v in rows.items()if json.loads(k)[0]==t}
def archive(n):
 assert sha(n+'.epro2')==read(n+'-export.json')['result']['sha256']
 assert zipfile.ZipFile(n+'.epro2').testzip()is None
 return read_export(n+'.epro2')['docs']
def compmap(q):return {z['designator']:z for z in q['result']['components'] if z.get('designator')}
def items(prefix,pag):return compmap(read(prefix+'-'+pag+'-list.json'))
if __name__=='__main__':
 a=archive('entry'); old=read_export(R5/'final16.epro2')['docs']
 changed=[(k,v['kind'],v.get('meta',{}).get('title'),v.get('deleted'))for k,v in a.items()if k not in old or old[k]['sha256']!=v['sha256']]
 print(len(a),len(old),len(changed),changed[:15],set(old)-set(a))
 for k in [pcb,*pages.values()]:
  x=a[k]['rows'];y=old[k]['rows']
  print(k,Counter(json.loads(key)[0] for key,val in x.items()if y.get(key)!=val),Counter(json.loads(key)[0]for key in y if key not in x))
 for p in pages:
  if Path('base-'+p+'-list.json').exists():print(p,' '.join(items('base',p)))

