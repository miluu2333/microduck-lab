from direct7 import *
check('b')
a=archive('prior7');b=archive('done7')
diff=[k for k,v in a.items()if k not in b or b[k]['sha256']!=v['sha256']]
print('changed',diff, 'added',set(b)-set(a))
assert set(diff)=={pages['a'],pages['b']}and a[pcb]['rows']==b[pcb]['rows']
t=nlist('directB-net.json');nets=pd(t)
assert len(t)==64 and 'F1'not in t and 'F2'not in t
out=here.parent/'MaixCAM-Pro-R7'/'交付';out.mkdir(parents=True,exist_ok=True)
rows=[]
for p,s,n in [('a','LEFT',0),('b','RIGHT',1)]:
 u='U'+str(4+n);l='L'+str(1+n);r='R'+str(27+n);rp='RP'+str(1+n)
 v=nets[u];f='direct'+p.upper()+'-'+p
 assert all(v[str(j)]=='VBAT_3S'for j in (6,7,8,22))
 assert all(v[str(j)]=='GND'for j in (1,2,3,21))
 assert all(v[str(j)]=='SW_'+s for j in (12,13,14,23))
 assert v['17']==nets[l]['2']==nets[r]['1']=='CSP_'+s and v['18']==nets[r]['2']=='+7V4_SERVO'
 assert v['16']==nets[rp]['3']=='FB_'+s and nets[rp]['1']==nets[rp]['2']=='TRIM_'+s
 assert v['19']==v['20']==''
 assert all(x['noConnected']for x in items('direct'+p.upper(),p)[u]['pins']if x['pinNumber'] in ['19','20'])
 assert read(f+'-read.json')['result']['check']['summary']['total']==0
 for ref in sorted(items('direct'+p.upper(),p)):
  for num,net in nets[ref].items():rows.append([p.upper(),ref,t[ref]['props']['Manufacturer Part'],t[ref]['props'].get('Value'),num,net or 'NC'])
 shutil.copyfile('direct-'+p+'.png',out/(p.upper()+'路原理图.png'))
drc=read('directB-b-drc.json')['result']
print([(w['rule'],set(i['sheet']for i in w['raw']['primitives']))for w in drc['violations']])
with (out/'双路逐脚核对.csv').open('w',encoding='utf-8-sig',newline='')as f:
 w=csv.writer(f);w.writerow(['通道','位号','型号','参数','引脚','保存后网络']);w.writerows(rows)
shutil.copyfile('done7.epro2',out/'MaixCAM_Pro_R7.epro2')
assert sha(out/'MaixCAM_Pro_R7.epro2')==sha('done7.epro2')
print(out,sha('done7.epro2'))
