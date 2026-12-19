from plan import *
import re,struct
pack=Path('交付')
audit=pack/'核对记录'
rel=Path('EasyDuck_MaixCAM_Pro_R5.zip')
for k in ['布线复核.md','MaixCAM_Pro_R5.html']:
 s=(pack/k).read_text('utf-8-sig')
 urls=re.findall(r'\]\(([^)]+)\)',s)if k.endswith('.md')else re.findall(r'href="([^"]+)"',s)
 for url in urls:
  if url.startswith('https://'):continue
  assert (pack/url).is_file(),url
 print(k,len(urls))
assert sha(pack/'MaixCAM_Pro_R5.epro2')==read('final16-export.json')['result']['sha256']
assert zipfile.ZipFile(pack/'MaixCAM_Pro_R5.epro2').testzip()is None
assert sha(pack/'嘉立创现场.png')==sha(audit/'final16-viewport.png')==sha(audit/'first15-viewport.png')
for f in pack.glob('*.png'):
 w,h=struct.unpack('>II',f.read_bytes()[16:24]);print(f.name,w,h)
 assert w>1550 and h>1024
for csvf in audit.glob('*.csv'):
 rows=list(csv.reader(csvf.open('r',encoding='utf-8-sig')));assert len(rows)>1 and all(len(m1)==len(rows[0])for m1 in rows),csvf
for jf in audit.glob('*.json'):
 x=read(jf);assert x is not None
assert read(audit/'final16-drc.json')['total']==0 and read(audit/'网页检查.json')['nets']==44
proof=read(audit/'范围与结论.json')
assert proof['after']==sha(pack/'MaixCAM_Pro_R5.epro2')and proof['before']==sha('before.epro2')
files=sorted([f for f in pack.rglob('*')if f.is_file()and f.name!='SHA256SUMS.txt'])
manifest=pack/'SHA256SUMS.txt'
manifest.write_text(''.join(sha(z)+'  '+z.relative_to(pack).as_posix()+'\n'for z in files),'utf-8')
with zipfile.ZipFile(rel,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7)as a:
 for f in files+[manifest]:a.write(f,'MaixCAM_Pro_R5/'+f.relative_to(pack).as_posix())
with zipfile.ZipFile(rel)as a:
 assert a.testzip()is None
 for f in files+[manifest]: assert hashlib.sha256(a.read('MaixCAM_Pro_R5/'+f.relative_to(pack).as_posix())).hexdigest()==sha(f)
 print('archive',len(a.namelist()),rel.stat().st_size,sha(rel))

