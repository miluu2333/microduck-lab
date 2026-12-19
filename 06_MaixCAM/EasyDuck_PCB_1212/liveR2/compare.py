from build import *
s=get('EasyDuck_R2_SCH.epro2');refs={};
for u in pages[:6]:
 t=s[u];r={v['Designator']:v for k,v in at(t).items()if v.get('Designator')};print(u,len(r),set(refs)&set(r),[v.get('value') for v in t['ATTR'].values() if v.get('key')=='NET' and v.get('value') in ['EN_HEAD','EN_LEFT','EN_RIGHT','FAN_5V','VCC5V0_SYS','+7V4_LEFT','+7V4_HEAD','+7V4_RIGHT']]);refs.update(r)
print(len(refs),[(r,refs[r].get('Value'),refs[r].get('Supplier Part'),refs[r].get('Unique ID'))for r in ['SW1','U7','R6','R25','F4','R20']]);print('other edits',[(k,v['META']['META']['title'])for k,v in docs.items()if k not in pages[:5] and k in s and 'META' in v and any(s[k].get(t)!=d for t,d in v.items() if t not in ('DOCHEAD',)and d)][:14]);
b=json.load(open('pcb0.json',encoding='utf-8-sig'));print(b.keys());print(str(b.get('components',[0])[0])[:550]);print([(k,str(v)[:130])for k,v in b.items() if k not in ['components','context']]);print(load('leftend')['check']['findings'][0]);
