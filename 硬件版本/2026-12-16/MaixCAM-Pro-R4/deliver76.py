from audit76 import *
import pymupdf as pdf,io
def finish():
 d=read(evidence/'scope.json')
 g=read(evidence/'7V4-clearance.json')
 h=hashfile(out/'MaixCAM_Pro_R4.epro2')
 assert g['source']==d['source']['final']==h==read('final-export.json')['result']['sha256']
 assert len(g['readings'])==8 and all(x['nearest']['gap_mm']>0 for x in g['readings'].values())
 assert len(set(d['padmap']))==76
 assert len(list(csv.DictReader((evidence/'焊盘与网络.csv').open('r',encoding='utf-8-sig'))))==245
 assert len(list(csv.DictReader((evidence/'器件位置与选型.csv').open('r',encoding='utf-8-sig'))))==76
 assert d['snapshots'][0]['sha256']==hashfile(evidence/'A1/snapshot.png')==hashfile(evidence/'A2/snapshot.png')
 cp=pdf.open(out/'MaixCAM_Pro_R4.pdf')
 assert len(cp)==5 and len(cp[4].get_links())==3 and all(abs(x.rect.width-841.9)<1.5 and abs(x.rect.height-595.3)<1.5 for x in cp)
 assert all('未完成布线' in p.get_text().replace(' ','')for p in cp)
 for key in ['a','b','bus']:
  z=Path('review-'+key+'-net.json')
  official,mp=nets(z);assert mp==d['padmap']
  assert read('review-'+key+'-drc.json')['result']['summary']['error']==0
  if key=='bus':
   save(evidence/'原理图网表.json',official)
  for rule in ('layout-lint','bridge-check'):
   assert read('review-'+key+'-'+rule+'.json')['ok']
 t=[['舵机位号','对应部位','引脚','电源网络','相邻地脚','中脚到地焊盘边缘间距 mm','最邻近异网','相对异网间距下界 mm','同端 DATA 现有线段 ID','新增泪滴记录 ID','对应当前焊盘 ID','对应过期焊盘 ID']]
 for r,tag in [('U9','左腿'),('U2','右腿'),('U3','头颈')]:
  x=g['readings'][r+'.2']
  c=parts('final-parts.json')[r]
  orig=next(q['primitiveId'] for q in c['pads']if q['net']=='DATA')
  row=next(q for q in d['copper']['teardropExtra']if q['reference']==orig)
  prev=next(q for q in d['copper']['teardropExtra']if q['sameTrack']==row['sameTrack']and not q['currentPad'])
  t.append([r,tag,'2',net,x['GND']['ref'],x['GND']['gap_mm'],x['nearest']['othernet'],x['nearest']['gap_mm'],row['sameTrack'],row['id']+' / '+prev['id'],orig,prev['reference']])
 writecsv(evidence/'舵机供电间距和泪滴.csv',t)
 readme="""# EasyDuck · MaixCAM Pro 扩展板

## 在哪里查看

- 目标是“MaixCAM Pro 扩展板”下的 PCB_1 和 Schematic_1。嘉立创原生文件是整个工程的导出快照。工程中的“MaixCAM Pro 扩展板 · 2S直供 R4”是独立旧方案，与本次的降压版分开。另两块板也保持原状。
- 交互网页可本地离线使用。点击焊盘或下拉选择网络，按 Esc 还原。底面按从板背看显示。板面图是简化的器件包络和工程焊盘，原始截图见核对记录/A2/snapshot.png。
- 五页检查图册包含双面布局、A 路、B 路、舵机接口和投板前核对事项。“原理图”文件夹保留三个嘉立创 CLI 电路选区导出图，未带旧模板图签。图册中隐藏了选区底格。部分旧模板图签仍留有原项目名，请以工程目标板和图页关联为准。
- 只完成原理图和 PCB 布局。两轮保存回读确认器件、网络、布局和原有走线，状态为 live-verified。间距及装配基于离线模型验证，状态为 offline-verified。未完成布线，禁止据此投板或上电。

## 两条需要分清的电源网络

| 网络 | 引脚 |
| --- | --- |
| VBAT_3S | J6.2、F1.1、F2.1、F4.1 |
| +7V4_SERVO | R27.2、R28.2、U4.18、U5.18、C2.1、U9.2、U2.2、U3.2 |

原 J3、J4、J5 是分支供电焊盘，两个焊点分别为降压输出和地。现已从原理图、网表和 PCB 移除。调压支路的反馈上臂接各自的 CSP，两个 1.5 mΩ 采样电阻后端才合并。5 V 辅助电源保留。三只座均按 1 DATA、2 +7V4_SERVO、3 GND 定义。舵机脚序与选用线束还须实物核对。

当前中脚到同座地焊盘的边缘间距约 0.50 mm。中脚与既有异网铜箔的最小估算间距约 0.30 mm，位置在 U9.2 与 DATA 线之间。核算使用顶底面焊盘、线段、过孔和泪滴的保守几何包络，未计入焊料、金属杂物、支架、线束和后续铜箔。数值可查“舵机供电间距和泪滴.csv”。不能由此认定实物绝无短路风险。

## 尚未关闭的风险

1. PCB 原生 DRC 仍有 194 项 Connection Error。原理图有一项沿用的 ATTRMATCHCODE 告警。独立 PCB 检查另有 51 个警告和 3 个提示，详细列表在 final-check.json。43 个警告涉及隐藏的 3D 属性，其余包括已有走线、电源铺铜和 C2 距离。C2 是公用母线储能电容，不能替代芯片的本地去耦。
2. 75 段原线和 1 个过孔未改变。EDA 在原 DATA 线端附加 6 条同网泪滴记录，3 条对应当前焊盘，另 3 条为中间记录。与原轮廓的最大坐标差约 0.00102 mm。生产前需检查这三处重复记录与历史关联。原始归档仍保留两条旧 POURED 记录，现场 CLI 的当前铺铜边界与落铜清单均为空。未加线或重铺铜。
3. J6 的供电经过两只 10 A 输入保险丝分别进入主降压支路，F4 为 5 V 支路。三只舵机座没有单路独立过流保护。单触点最大 4 A，禁止由一只座向多只舵机串供。评估实际舵机堵转、制动回灌与单支路过流保护。以实测确定允许电流，不能按整板 30 A 连续能力使用。
4. 原板间距约 12.10 mm 时模型有干涉。按约 22.76 mm 板间距模拟的数值见图册。22 mm 隔柱加约 0.76 mm 凸台是试装建议，未变更结构件或接口坐标。原排针不够直接对插，需匹配的加高对接件或转接线。顶面余量和底面间隙需以整机复测为准。
5. 布线后复核输入去耦、开关回路、独立采样引线、接插件及正负电流通路、热设计和保护协调。先进行断电绝缘与极性检查，再使用具有限流和保护的设备进行分路验证。没有实物试验结果。

## 核对依据

- [NDP23A5QB Rev 2.2 第 12 页双路示例](https://datasheet.lcsc.com/datasheet/pdf/98772decf8eb1176994103357d65031c.pdf?productCode=C7420591#page=12)
- [TE 292253-3 接口规格](https://www.te.com/en/product-292253-3.html)
- [Littelfuse 0451010.MRL 额定值](https://www.digikey.com/en/products/detail/littelfuse-inc/0451010-MRL/813069)

导出校验已核对原生 ZIP 结构和 SHA-256。两次回读均来自当前编辑器的已保存项目。未将归档重新导入新工程做恢复测试。“核对记录”中的坐标表单位为 mm，JSON 里的 CLI 原始板图数据可能使用 mil。文件校验表见 SHA256SUMS.txt。
"""
 (out/'先读我.md').write_text(readme,'utf-8')
 checks=out/'SHA256SUMS.txt'
 subs=sorted(f for f in out.rglob('*') if f.is_file() and f!=checks)
 checks.write_text(''.join(hashfile(f)+'  '+f.relative_to(out).as_posix()+'\n' for f in subs),'utf-8')
 zpath=root/'MaixCAM_Pro_R4.zip'
 with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7)as file:
  for fp in subs+[checks]:
   file.write(fp,fp.relative_to(out).as_posix())
 with zipfile.ZipFile(zpath)as file:
  assert file.testzip()is None and len(file.namelist())==len(subs)+1
  for line in file.read(checks.name).decode('utf-8').splitlines():
   checksum,name=line.split('  ',1)
   assert hashlib.sha256(file.read(name)).hexdigest()==checksum
  assert zipfile.ZipFile(io.BytesIO(file.read('MaixCAM_Pro_R4.epro2'))).testzip()is None
  print(len(file.namelist()),'items;',zpath.stat().st_size,'bytes; archive',hashfile(zpath)[:18])
 print('native verified',h)
if __name__=='__main__':finish()

