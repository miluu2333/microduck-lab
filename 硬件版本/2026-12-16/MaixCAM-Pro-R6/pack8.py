from trim8 import *
a=archive('prior8');b=archive('done8')
diff=[k for k,v in a.items()if k not in b or b[k]['sha256']!=v['sha256']]
print('changed',diff,'added',Counter(v['kind']for k,v in b.items()if k not in a))
assert set(diff)=={pages['a'],pages['b']} and a[pcb]['rows']==b[pcb]['rows']
t=nlist('align8B-net.json');assert len(t)==64
out=here.parent/'MaixCAM-Pro-R8'/'交付';out.mkdir(parents=True,exist_ok=True)
rows=[]
for p in 'ab':
 check8(p)
 for r,num in refs(p).items():
  c=t[r]['props'];old=orig[r]['props']
  rows.append([p.upper(),r,old['Value'],c['Value'],c['Manufacturer Part'],c['Supplier Part'],c['Supplier Footprint']])
 shutil.copyfile('trim8-'+p+'.png',out/(p.upper()+'路原理图.png'))
drc=read('align8B-b-drc.json')['result']
print([(w['rule'],set(i['sheet']for i in w['raw']['primitives']))for w in drc['violations']])
with (out/'调压器件变更.csv').open('w',encoding='utf-8-sig',newline='')as f:
 w=csv.writer(f);w.writerow(['通道','位号','原阻值','现阻值','型号','立创编号','封装']);w.writerows(rows)
shutil.copyfile('done8.epro2',out/'MaixCAM_Pro_R8.epro2')
assert sha(out/'MaixCAM_Pro_R8.epro2')==sha('done8.epro2')
print(out,sha('done8.epro2'))
