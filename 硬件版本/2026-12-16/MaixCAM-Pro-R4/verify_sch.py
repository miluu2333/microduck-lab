from power4 import *
def verify_net(fn,phases,obsolete=True):
 raw,n=nets(fn)
 base,nbase=nets('net0.json')
 chk=set()
 for k in phases:
  chk |= set(groupby(k))
 expected={r:(n1[r] if r in chk else v)for r,v in nbase.items() if r not in gone or obsolete}
 for r,m in added.items():
  if m in chk:expected[r]=n1[r]
 assert set(n)==set(expected),[set(n)^set(expected),len(n),len(expected)]
 bad=[(r,k,v,n[r].get(k))for r,c in expected.items()for k,v in c.items()if n[r].get(k)!=v]
 assert n==expected,bad
 for r,c in raw.items():
  s=base[added.get(r,r)]['props'];v=c['props']
  keys=['Manufacturer Part','Supplier Part','FootprintName','Value','Add into BOM','Convert to PCB']
  if r not in added:keys+=['Unique ID']
  assert all(s.get(q)==v.get(q)for q in keys),(r,[(q,s.get(q),v.get(q))for q in keys if s.get(q)!=v.get(q)])
 print('official netlist verified',len(n),sum(len(v)for v in n.values()),sorted(r+'.'+q for r,c in n.items()for q,v in c.items() if v==net))
 if not obsolete:
  assert len(n)==79
  save('expected-79.json',n)
  save('native-bom.json',{r:v['props']for r,v in raw.items()})
  csvdata=[['位号','制造商型号','立创编号','值','封装','装配','关联ID']]+[[r]+[v['props'].get(k,'')for k in ['Manufacturer Part','Supplier Part','Value','FootprintName','Add into BOM','Unique ID']] for r,v in sorted(raw.items())]
  with open('parts79.csv','w',newline='',encoding='utf-8-sig')as f:csv.writer(f).writerows(csvdata)
def screenpic(name):
 from PIL import Image
 im=Image.open(name+'-after.png')
 im.thumbnail((1470,1100));im.save('view-'+name+'.png')
if __name__=='__main__':
 verify_net(sys.argv[1],sys.argv[2].split(','),len(sys.argv)<4)
