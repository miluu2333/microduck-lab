from build import *
import csv,hashlib
src='EasyDuck_R2_SCH.epro2';s=get(src);r={};ids=collections.defaultdict(list)
for u in pages[:6]:
 for i,v in at(s[u]).items():
  if v.get('Designator'):
   assert v['Designator'] not in r;r[v['Designator']]=v;ids[v.get('Unique ID')].append(v['Designator'])
dup={k:v for k,v in ids.items()if not k or len(v)>1};print(len(r),'duplicated or missing',dup)
files=['powerdone','ttlcheck','headend','leftend','rightend'];nets={}
with open('R2_实读网络.csv','w',encoding='utf-8-sig',newline='')as f:
 w=csv.writer(f);w.writerow(['页面','器件','引脚','网络','原理图唯一编号']);
 for fn,u in zip(files,[aux,ttl,head,left,right]):
  for n in load(fn)['nets']:
   for p in n['pins']:
    ref,num=p.split('.');nets[p]=n['net'];w.writerow([s[u]['META']['META']['title'],ref,num,n['net'],r[ref].get('Unique ID')])
for net,pins in {'FAN_5V':'SW1.1 CN15.1 C3.2 D60.1','VCC5V0_SYS':'L4.2 SW1.2 R6.2 R21.1 R23.1 R25.1','EN_AUX':'U7.2 R20.2 U10.4 C18.2','PWR_ON':'R5.2 U7.1','GND':'U7.3 CN15.2 R20.1 R22.2 R24.2 R26.2','VBAT_3S':'J6.2 F1.1 F2.1 F3.1 F4.1','MODE_HEAD':'R14.1 U6.10','+7V4_LEFT':'U9.2 L1.2','+7V4_RIGHT':'U2.2 L2.2','+7V4_HEAD':'U3.2 L3.2','EN_LEFT':'U4.1 R21.2 R22.1','EN_RIGHT':'U5.1 R23.2 R24.1','EN_HEAD':'U6.1 R25.2 R26.1'}.items():
 for p in pins.split():

  assert nets[p]==net,(p,nets[p],net)
assert not nets.get('SW1.3') and pinrows('swapped')['SW1']['pins'][2]['noConnected'];print('pins',len(nets));print('hash',hashlib.sha256(Path(src).read_bytes()).hexdigest());b=[json.load(open('pcb'+k+'.json',encoding='utf-8-sig'))for k in '012'];assert len({v['semanticSha256']for v in b})==1
print('sch changed',[(k,v['META']['META']['title'])for k,v in docs.items()if k in s and 'META' in v and any(s[k].get(t)!=d for t,d in v.items() if t not in ('DOCHEAD',)and d)][:12]);
report=f'''# EasyDuck R2 / 现场修改检查点（2026-12-12）

仅原理图已更新。EasyDuck_R2_SCH.epro2 内含新原理图与未同步的旧 PCB。不要下单、制板或用于直接上电验证。before.epro2 是改前完整备份。

五页均已保存并导出。目标六页 {len(r)} 个位号，重复或缺失唯一编号：{dup or '未发现'}。R2_实读网络.csv 仅覆盖五个修改页的已命名或自动编号网络，不含明确 NC、其他页面或整板布线信息。现场脚号以此表为准，取代旧预排接线表。

- U7.2 控制辅助降压使能，U7.1 通过 R5 接保险后电源，U7.3 接地。R20 为 47 kΩ。R6 为 220 kΩ、R19 为 30 kΩ，标称输出 5.00 V，未实测。F4 采用 3 A 保险，需按启动电流及实际负载核定。
- SW1.2 接 VCC5V0_SYS，SW1.1 接 CN15.1，SW1.3 明确 NC；CN15.2 接地。无 PWM 及温控。U7 为电子启停，不隔离电池，USB 或其他 5 V 反灌可能使能舵机。
- U9/U2/U3 的 2 脚分接左、右、头颈，1 脚 DATA，3 脚 GND；线束顺序待实物确认。U4/U5/U6 分别用两只 10 kΩ 分压使能，U6.10 接 R14.1。C11 为无极性 MLCC，存在引脚顺序告警。
- 仍未解决 MaixCAM 5 V 供电入口、USB 防反灌、UART3/PWM14 到实际 MaixCAM IO 的分配和电平兼容。旧 H2/H3 页未改。未做全工程 ERC、PCB DRC 或负载测试。
- PCB_1 已确认绑定 Schematic_1。导入返回 confirm=no-dialog、verified=false，导入前、后、保存重开后三次读取均为 69 件，语义哈希均为 {b[0]['semanticSha256']}。未改层叠、开孔、布局或布线。不要清板重导；须修复连接器确认流程，再核对 88 个位号及网络。原 15 mm 风扇孔型仍需实物确认。'''
Path('R2_现场检查.md').write_text(report,encoding='utf8');
with zipfile.ZipFile('EasyDuck_R2_现场检查点.zip','w',zipfile.ZIP_DEFLATED)as z:
 for f in [src,'before.epro2','R2_现场检查.md','R2_实读网络.csv','import.json','pcb0.json','pcb2.json']:z.write(f)
print(zipfile.ZipFile('EasyDuck_R2_现场检查点.zip').testzip())

