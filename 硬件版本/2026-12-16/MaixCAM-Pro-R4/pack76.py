from preview76 import *
import shutil
def begin(num,sect,title,sub):
 return f"""<section class="sheet" id="p{num}">
 <header><div class="cap"><b class="bmark"></b>EASYDUCK &nbsp; / &nbsp; MAIXCAM PRO <i></i> {sect}</div><span class="status">仅布局 &nbsp;·&nbsp; 未完成布线</span></header>
 <div class="title"><h1>{title}</h1><p>{sub}</p></div>"""
def end(num):
 return f'<footer><div>MaixCAM Pro 扩展板 &nbsp; / &nbsp; PCB_1 &nbsp; · &nbsp; 2026.12.16</div><b>R4 &nbsp; &nbsp; {num:02d} / 05</b></footer></section>'
def cap(h,s):return f'<div><b>{h}</b><p>{s}</p></div>'
def mini(s,t):return f'<div class="mini"><b>{s}</b>{t}</div>'
def raw(k):
 data=Path('circuit-'+k+'.svg').read_bytes()
 assert data.count(b'id="gridBg"')==1 and data.count(b'<style>')==1
 data=data.replace(b'<style>',b'<style>#gridBg{display:none} ',1)
 return f'<img class="schematic" alt="原理图 {k}" src="data:image/svg+xml;base64,{b64encode(data).decode()}">'
def points(xs):return '<div class="points">'+''.join(cap(t,v)for t,v in xs)+'</div>'
def layout():
 html=begin(1,'双面布局','三只舵机共用 7.4 V，已移除分支焊盘','板框 62.62 × 46.10 mm　·　固定 20 个器件位置　·　共 76 个器件')
 html+='<div class="boards">'
 for i,(t,c,s) in enumerate([('顶面','32 个器件','舵机座在左侧'),('底面','44 个器件','翻面观察，舵机座在右侧')],1):
  html+=f'<article><div class="bhead"><b>{t}</b><em>{c}</em><span>{s}</span></div>{draw(i)}</article>'
 html+='</div><div class="key">'+''.join(f'<span><i style="background:{color}"></i>{s}</span>'for color,s in [(pa,'降压 A'),(pb,'降压 B'),(aux,'5 V 辅助'),(io,'接口与逻辑'),('#fa8048','7.4 V 焊盘'),('#76a782','DATA'),('#95adbd','地')])+'<small>按工程坐标绘制器件包络和焊盘，孔形简化，省略飞线。</small></div>'
 html+=points([('电池输入','J6 接入 3S 电池。F1、F2 分别接两路降压电路，F4 接 5 V 辅助电源。'),('三个中脚都归入 +7V4_SERVO','U9 左腿、U2 右腿、U3 头颈的 2 脚用橙圈标出。J3、J4、J5 原供外接 7.4 V 负载，六个焊盘均已删除。'),('当前不能投板或上电','网络已同步。原有 75 段线和 1 个过孔保留，未新增走线或铺铜，仍有 194 项未连通。')])
 return html+end(1)
def power(i):
 isA=i==2
 s,v,l,rp,rs,fb1,fb2,f,ce,cc,cin,cml,en,bn,side=('A','U4','L1','RP1','R27','R9','R10','F1','C14','C15','C17、C40、C41','C11、C12','R21 / R22','LEFT','底') if isA else ('B','U5','L2','RP2','R28','R12','R13','F2','C24','C25','C27、C42、C43','C21、C22','R23 / R24','RIGHT','顶')
 html=begin(i,'降压原理图 / '+s,f'{s} 路降压与电流检测',f'{v} &nbsp; NDP23A5QB　·　{side}面主芯片　·　{f} 输入保护　·　{rp} 调压')
 html+='<div class="drawing">'+raw(s.lower())+'</div>'
 info=[(f'输入滤波　{f} / 10 A',f'{cin} 合计标称 660 µF。{cml} 各为 22 µF，需核算直流偏压下的实际容量。'),(f'输出采样　{l} / 6.8 µH',f'{ce} 和 {cc} 接 CSP_{bn}。{rs} 为 1.5 mΩ，电流流经它后汇入 +7V4_SERVO。'),(f'反馈调节　{fb1}、{fb2} 和 {rp}',f'分压上臂 63.4 kΩ，下臂 9.53 kΩ 加 0–1 kΩ 微调。按 1 V 基准，采样点约 7.02–7.65 V。')]
 if not isA:
  info[1]=('两路独立采样，输出共用','L2 后的 C24、C25 和 R28 位于 B 路。两路只在采样电阻后汇合，开关节点和反馈各自独立。')
  info[2]=('调压需要两路分别校准','目标为 7.4 V 时，微调电阻的理论值约 376 Ω。实际母线电压还受负载、采样压降与走线电阻影响。')
 return html+points(info)+end(i)
def bus():
 html=begin(4,'舵机接口原理图','三路舵机同序供电，共用 DATA 总线','U9 左腿　·　U2 右腿　·　U3 头颈')
 html+='<div class="drawing">'+raw('bus')+'</div>'
 html+=points([('舵机接口　TE 292253-3','1 脚为 DATA，2 脚为 +7V4_SERVO，3 脚为 GND。7.4 V 与 12 V 输入之间没有直通跳线。'),('主板排针与 ToF','J1 对应 H2 的 8 针，承载 UART1 和方向信号。J2 对应 H3 的 12 针，通过 J7 引出 ToF 接口。'),('供电限制','每座只带一只舵机。TE 标注单触点最大 4 A，必须实测各路启动、堵转峰值和温升，禁止串接供电。')])
 return html+end(4)
def notes():
 html=begin(5,'核对记录','投板前还需验证什么','仅变更目标 PCB、两页降压与舵机接口，移除原头颈独立降压页')
 html+='<div class="review"><article><h2>01　原理图与 PCB</h2>'
 html+=cap('两次回读结果一致','原生网表含 76 个器件、239 个逻辑引脚。逐一核对 245 个物理焊盘和 44 个网络。固定件、板框、安装孔和风扇孔未移动。')
 html+=cap('工程范围','导出包共 383 份文档，其中 378 份与修改前一致。其他三块 PCB 未改动。原理图 DRC 无错误，原 5 V 页有 1 项 ATTRMATCHCODE 属性告警。')
 html+=cap('PCB 仍有未连通项','原生 DRC 报告 194 项未连通，未报短路。复核原有 SERVO_TX 断头、DATA 转角、R3 同网过焊盘和相邻信号并行段。电源和地仍需布线与铺铜。')
 html+=cap('泪滴和丝印','EDA 在三处 DATA 线端自动生成了 6 条同网泪滴记录。出生产文件前要检查重复和过期引用。102 项可见丝印通过位置检查，另有 43 项隐藏属性告警。')
 html+='</article><article><h2>02　装配间隙</h2>'
 html+=cap('原板间距约 12.10 mm，存在干涉','两版 MaixCAM Pro 主板的 STEP 模型均与 C24、RP1、C27 的器件包络相交。60173 还会碰到 L1。')
 html+='<table><thead><tr><th>主板模型</th><th>板间距</th><th>最小余量</th></tr></thead><tbody><tr><td>60173</td><td>22.76 mm</td><td>5.06 mm</td></tr><tr><td>60174</td><td>22.76 mm</td><td>7.28 mm</td></tr></tbody></table>'
 html+=cap('建议先试装加高方案','按 22 mm 隔柱和约 0.76 mm 凸台计算。42 个底面非对插件的包络均未碰撞。顶面距支架最小约 2.30 mm，受 C14 限制。')
 html+=cap('安装前复核','排针改用匹配的加高对接件或转接线。复核线束弯折、外壳、螺柱绝缘与振动间隙。间隙来自模型计算，尚无实物试装数据。')
 html+='</article><article><h2>03　供电与防短路</h2>'
 html+=cap('保留电流采样元件','R27 和 R28 负责两路电流采样。三组外接分支已经删除，仍应避免金属件接触通孔焊点，并为每个舵机支路评估独立过流保护。')
 html+=cap('整板没有 30 A 额定结论','厂商双路示例为 5 V / 30 A。若换成 7.4 V / 30 A，按 11.1 V 输入、90% 效率和均分估算，每路输入约 11.1 A，已高于 10 A 保险丝标称值。')
 html+=cap('先检查均流，再确定负载','只考虑 1.5 mΩ 采样电阻，10 mV 设定差就可能造成约 6.7 A 电流差。需实测启动、反灌、负载跃变、压降和温升。')
 html+=cap('布线后的检查','复核电流回路、采样引线、保险丝分断能力和电池保护。清除 DRC 问题后，在限流条件下逐路验证，再接舵机。')
 html+='</article></div>'
 html+='<div class="refs"><b>参考资料</b><a href="https://datasheet.lcsc.com/datasheet/pdf/98772decf8eb1176994103357d65031c.pdf?productCode=C7420591#page=12">NDP23A5QB Rev 2.2　页 4 / 9 / 12 ↗</a><a href="https://www.te.com/en/product-292253-3.html">TE　292253-3 触点规格 ↗</a><a href="https://www.digikey.com/en/products/detail/littelfuse-inc/0451010-MRL/813069">Littelfuse　0451010.MRL ↗</a></div>'
 return html+end(5)
def compose():
 html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>EasyDuck · MaixCAM Pro 扩展板 | 双路 7.4 V</title><style>'+Path('style76.css').read_text('utf-8-sig')+'</style><body>'
 html+='<nav><a href="#p1">布局</a><a href="#p2">A 路</a><a href="#p3">B 路</a><a href="#p4">舵机</a><a href="#p5">检查</a><label>高亮网络<select id="pick"><option value="">全部</option>'
 opts=sorted({x for v in n76.values()for x in v.values() if x} - {net,'VBAT_3S','GND','DATA'})
 for n in [net,'VBAT_3S','DATA','GND']+opts:
  html+=f'<option>{esc(n)}</option>'
 html+='</select></label><button id="reset">还原</button><output id="info">点击焊盘查看同网引脚</output></nav>'
 html+='<main>'+layout()+power(2)+power(3)+bus()+notes()+'</main><script>'+Path('interact76.js').read_text('utf-8-sig')+'</script></body></html>'
 (out/'MaixCAM_Pro_R4.html').write_text(html,'utf-8')
if __name__=='__main__':compose()

