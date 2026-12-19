from switch9 import *
x=archive('prior9');y=archive('done9')
diff=[k for k,v in x.items()if k not in y or y[k]['sha256']!=v['sha256']]
print('changed',diff,Counter(v['kind']for k,v in y.items()if k not in x))
assert set(diff)=={pages[p]}and x[pcb]['rows']==y[pcb]['rows']
t=nlist('end9-net.json');expect=pd(net0)
z=items('end9',p)
for r in target:
 c=z[r];o=old[r]
 assert c['rotation']==o['rotation']and all(xy(c)[k]==v for k,v in xy(o).items())
 assert c['footprint']['name']==dev['footprint']and c['supplierId']=='C431548' and c['manufacturerId']=='SK12D07VG5'
 expect[r].update({'4':'','5':''})
 print(r,c['manufacturerId'],pd(t)[r])
 assert set(v['pinNumber']for v in c['pins']if v['noConnected'])==set(k for k,v in expect[r].items()if v=='')
assert pd(t)==expect,[(r,pd(t)[r],v)for r,v in expect.items()if pd(t)[r]!=v]
for r,v in t.items():
 assert v['props']['Unique ID']==net0[r]['props']['Unique ID']
 if r not in target:assert v['props']==net0[r]['props'],r
def get(k):return read('end9-usb-'+k+'.json')
print(get('read')['result']['check']['summary'],get('layout-lint')['summary'],get('drc')['result']['summary'])
assert get('read')['result']['check']['summary']==read('pre9-usb-read.json')['result']['check']['summary']
def bridges(d):
 return sorted((i['kind'],i['pins'],i['nets'])for i in d['result']['trees'])
assert bridges(get('bridge-check'))==bridges(read('pre9-usb-bridge-check.json'))
assert all(len(i['nets'])==1 and sum(i['nets'][0]in v.values()for v in pd(t).values())>=2 and all(pd(t)[pin.split(':')[0]][pin.split(':')[1]]==i['nets'][0] for pin in i['pins'])for i in get('bridge-check')['result']['trees'])
assert get('bridge-check')['result']['summary']['bridges']==0 and get('layout-lint')['ok']and get('drc')['result']['passed']
dst=here.parent/'MaixCAM-Pro-R9'/'交付';dst.mkdir(exist_ok=True,parents=True)
for a,b in [('done9.epro2','MaixCAM_Pro_R9.epro2'),('switch9.png','辅助电源与风扇.png'),('trim8-a.png','A路原理图.png'),('trim8-b.png','B路原理图.png')]:
 shutil.copyfile(a,dst/b);assert sha(a)==sha(dst/b)
with (dst/'元件变更.csv').open('w',encoding='utf-8-sig',newline='')as f:
 w=csv.writer(f);w.writerow(['位号','旧型号','新型号','立创编号','新参数','新封装'])
 for r in ['RP1','RP2','R9','R12','R10','R13','U7','SW1']:
  v=t[r]['props'];w.writerow([r,orig[r]['props']['Manufacturer Part'],v['Manufacturer Part'],v['Supplier Part'],v.get('Value')or 'SPDT 0.5 A',v['FootprintName']])
print('verified',len(t),sum(len(v)for v in pd(t).values()),dst)
