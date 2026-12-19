from plan2 import *
import pathlib,zipfile,sys,os
out=pathlib.Path('R2_双开关'); n={}
def net(k,s):
 for token in s.split():
  ref,pin=token.split('.');assert ref in pos and pin in [p['num'] for p in docs[fp[ref]]['PAD'].values()],token
  assert token not in n,token;n[token]=k
net('VBAT_3S','J6.2 F1.1 F2.1 F3.1 F4.1'); net('VIN_AUX','F4.2 U10.5 R5.1 C7.1 C8.1 C9.1');net('PWR_ON','R5.2 U7.1');net('EN_AUX','U7.2 U10.4 R20.1 C18.1');net('GND','J6.1 U7.3 U10.2 R20.2 C18.2 C7.2 C8.2 C9.2 R19.2 C19.2 C6.2 C3.2 D60.2 CN15.2 R14.2');net('LX_AUX','U10.6 C4.2 L4.1');net('BS_AUX','U10.1 C4.1');net('FB_AUX','U10.3 R6.2 R19.1 C5.2');net('VCC5V0_SYS','L4.2 C19.1 C6.1 R6.1 C5.1 SW1.2 R21.1 R23.1 R25.1');net('FAN_5V','SW1.1 CN15.1 D60.1 C3.1');net('NC_FAN','SW1.3');net('MODE_HEAD','U6.10 R14.1')
for j,(side,sr) in enumerate(zip(['LEFT','RIGHT','HEAD'],['U9','U2','U3'])):
 t=21+2*j;u='U'+str(4+j);net('VIN_'+side,f'F{1+j}.2 {u}.8');net('EN_'+side,f'R{t}.2 R{t+1}.1 {u}.1');net('GND',f'R{t+1}.2 {sr}.3');net('+7V4_'+side,f'L{1+j}.2 {sr}.2');net('DATA',sr+'.1')
with open(out/'R2_局部接线表.csv','w',encoding='utf-8-sig',newline='')as f:
 w=csv.writer(f);w.writerow(['候选网络（非整板网表）','引脚','备注']);
 for k in dict.fromkeys(n.values()):w.writerow([k,' / '.join(i for i,v in n.items()if k==v),'明确悬空，不能接地' if k=='NC_FAN' else '左右头颈按线束确认' if k.startswith('+7') else 'R2 离线建议，未同步'])
for pwr,fanOn in itertools.product([0,1],repeat=2):
 supply=12.6;ena=(supply*47/147 if pwr else 0);rail=5 if ena>1.5 else 0;servo=(rail*.5+4e-6*5000)>1.26;volt=rail if fanOn else 0;assert servo==bool(pwr) and volt==5*pwr*fanOn;print(pwr,fanOn,servo,volt)
for r,g in geom.items():
 assert all(board.buffer(-.30).contains(p)for p in pads[r]);assert g.distance(fan)>.25;assert min(g.distance(h) for h in holes)>.65
for r,s in itertools.combinations(pos,2):
 d=geom[r].distance(geom[s]) if pos[r][3]==pos[s][3] else min([geom[k].distance(through[m]) for k,m in [(r,s),(s,r)] if not through[m].is_empty] or [99]);assert d>.21,(r,s,d)
print(len(n),'pins checked',len(pos),'components');print('EN range',9*46.53/(101+46.53),12.6*47.47/(99+47.47));print('V5 estimate',.591*(1+220*.99/30.3),.609*(1+220*1.01/29.7));
text='''# EasyDuck · MaixCAM Pro 扩展板 / R2 双开关

**离线评审预排，非生产文件。** 依据 2026-12-11 01:52 的 EasyDuck 导出文件（PCB_1 / 23c5256d99aa8861）。原工程及 R1 不变。本目录的坐标为顶视投影，单位 mm；未处理正式底面封装镜像。DXF 中的机械投影及焊盘仅用于评审，不能直接加工或当作网表。

## 怎么用

| 右侧 U7 · PWR | 上沿 SW1 · FAN | 5 V 与三路舵机电源 | CN15 风扇 |
|---|---|---|---|
| 关 | 任意 | 关闭 | 停转 |
| 开 | 关 | 开启 | 停转 |
| 开 | 开 | 开启 | 直供标称 5 V，全速 |

前提是单一 3S 电源、无 USB 等外接电源反灌，表格为稳态逻辑，不是实板测试。U7 为电子关机，**不隔离电池**。断电检修、长期存放须拔电池。MaixCAM 若有单独 USB 供电，关 U7 不保证主控掉电。

## 拟改接法

- J6 接 3S。三路 F1～F3 输入不经过拨键。新增 F4 给 U10 辅助支路，保险丝封装借用 F1，额定电流须按负载和导线另选，不沿用 10 A。取消独立电池 U8，J15～17 暂不装。三组舵机 2 脚分开，U9、U2、U3 暂按左、右、头颈，不能保留原来的共用 VCC8.4V 连线。U6.10 补接 R14.1，52.3 kΩ 回 AGND。
- PWR：U7 保留 SS-12M12G5，右边 (52.40, 14.20)。将原电池主回路断开，U7.2 控制 U10.4；1 脚经 R5 100 kΩ 接 F4 后的 3S，3 脚接地。R20 47 kΩ 与 C18 100 nF 从 EN 接地，开态按 9～12.6 V、1% 分压估算 2.84～4.09 V（未计 EN 输入电流）。闭合 2–3 关机。TPS56A37 每路 EN 独立分压：5 V → 10 kΩ → EN → 10 kΩ → 地（R21/22、R23/24、R25/26），不得接 3S 原压。需测上电时序、掉电残压、使能回灌和堵转瞬态；5 V 若被外源反灌，可误使能舵机，接 USB 前先确认隔离。
- FAN：原风扇电路只有电子控制，另加与 U7 同封装的手动 SW1，上沿 (40.55, 37.14)。SW1.2 接稳压 5 V，SW1.1 接 CN15.1 风扇正，SW1.3 留空，CN15.2 接地。D60 阴极接正、阳极接地，C3 并在接口，需复核二极管浪涌。移除 Q9、Q10、R298～300，不使用 PWM0_M0 和温控 GPIO。两只开关的 2–1 均为开，按实物通断方向确认 ON/OFF 丝印与小电流触点可靠性。风扇直供不是直接接 3S！
- U10 SY8113B：R6 上臂改为 220 kΩ，R19 下臂 30 kΩ，0.6 × (1+220/30) = 5.00 V。按 0.591～0.609 V 基准与 1% 电阻估算约 4.84～5.17 V，不含动态、纹波和线路压降。需核对 MaixCAM 电源接口、风扇启动电流及合计功耗。详细接线表仅覆盖部分网络，电容脚号为候选分配，须与实物和最新版原理图对照。

## 机械及验证范围

保留 62.625 × 46.098 的外框、四孔、排针。背面风扇正对 CPU 投影 (31.447, 13.472)，按 15 mm 方扇、12 mm 孔距、4×Ø1.7、Ø13.5 通风口占位，待风扇图纸核实。U7、SW1 等板边器件本体有意伸出板框。核对结构壳体、拨杆行程、螺丝头、安装柱和插线净高。

88 个候选位号（顶面 52 / 底面 36），二维包络及对面通孔最近间距 0.216 mm，焊盘距外缘最小 0.493 mm，风扇方框至元件最近 0.560 mm。开关状态按标称电路做逻辑检查，非 SPICE、ERC、DRC 或实测。仍要确认主控取电、UART3 与 MAIX_UART1 映射、方向控制和 3.3 V 逻辑兼容；未做正式原理图同步、布线、铺铜及载流温升核验。

资料：[TPS56A37](https://www.ti.com/lit/ds/symlink/tps56a37.pdf)；[SY8113B](https://atta.szlcsc.com/upload/public/pdf/source/20161125/1480067827505.pdf)；[MaixCAM Pro](https://wiki.sipeed.com/hardware/zh/maixcam/maixcam_pro.html)。'''
(out/'R2_双开关说明.md').write_text(text,encoding='utf8');
with zipfile.ZipFile('EasyDuck_R2.zip','w',zipfile.ZIP_DEFLATED)as z:
 for f in out.iterdir():z.write(f,f.name)
with zipfile.ZipFile('EasyDuck_R2.zip')as z:print(z.namelist(),z.testzip())
