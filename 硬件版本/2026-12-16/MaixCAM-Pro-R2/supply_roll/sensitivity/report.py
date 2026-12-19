"""Summarize existing archives only."""
from audit import *
rows=read(HOME/'summary.json')
assert len(rows)==5
lines=['# 轮滑固定步态的供电敏感性','',
       '固定 7.40 V 开发出的前摆 0.180 rad、抬腿 0.170 rad，采用同一个开发种子 914。以下仅比较电压变化对原 FT/BAM 系统的影响。各档各一圈，本表保留全部试验结果，均不计入 7.40 V 的独立留出。','',
       '[参数与文件指纹](protocol.json) · [7.40 V 匹配复现](reproduction.json) · [逐组数据](summary.csv) · [机读结果](summary.json) · [上级留出](../README.md)','',
       '| 电压 V | 物理点数 | 首次过线 s | 全程绝对峰值 mm | 全程 RMS mm | 超限点 | 过线后半径峰值 mm | 终点半径 mm | 末 4 s 峰速 mm/s | 结果 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
for r in rows:
    root=f.result(round(r['voltage']*100))
    label=f"[{r['voltage']:.2f}]({root.relative_to(HOME).as_posix()}/{f.KEY}.json)"
    ans=['通过' if r['approved'] else r['reason']]
    keys=['samples','crossing5_s','peak_mm','rms_mm','excess_count','postpeak_mm','final_mm','last4_mm_s']
    values=[label]+[show(r.get(k)) for k in keys]+ans
    lines.append('| '+' | '.join(values)+' |')
lines.extend(['',
   f"一共 {sum(r['approved'] for r in rows)} / 5 个测试点在本次固定扰动下通过。最差全程横偏 {max(r['peak_mm'] for r in rows):.6f} mm，首次满足整圈条件的正向越线后最远半径 {max(r['postpeak_mm'] for r in rows if r.get('postpeak_mm') is not None):.6f} mm。未完成一圈或未通过原计分的试验一律不算通过。",
   ''])
for r in rows:
    if not r['approved']:
        lines.append(f"- {r['voltage']:.2f} V 失败，原因 {r['reason']}。横向首次超过 5 mm 的时刻为 {show(r.get('first_excess_s'))} s，过线后半径超限点数为 {show(r.get('postexcess_count'))}。")
lines.extend(['','## 控制和评分条件','',
    '7.02 V 这一圈距横向上限仅剩 0.261133 mm。首次过线时间从 7.02 V 的 333.060 s 降到 7.65 V 的 238.235 s，横向峰值没有随电压单调变化。开发种子 914 同时用于 7.40 V 参数选择，这五组结果不能替代独立留出。','',
    '先在独立子目录用 7.40 V 和原开发种子重放。位置轨迹、14 轴动作、JPEG 解码后抽存图像及帧号、视觉与控制估计、指令发送和预计到达时隙均与 7.40 V 档原开发记录逐项一致。随后 7.02、7.65、7.25、7.55 V 按此顺序从原始站姿分别起步。电压在 FT 工厂创建模型时传入，同时检查力矩上限，不更改位姿、接触、质量、摩擦或时间步长。单个低优先级进程，每个计算库限制为一个线程。','',
    '原 10 Hz RGB 经 JPEG 质量 82 编解码。陀螺、加速度、头部关节各轴噪声标准差为 0.003 rad/s、0.02 m/s² 和 0.0005 rad。75 Hz 发送 4096 格量化后的 14 轴目标，每包独立模拟 5 或 10 ms 延迟，后者概率 20%。仅模拟输出，不接触实际设备。','',
    '保留原完整方向过线规则。由原始坐标重新计算每个 5 ms 样本到最近赛道中心线的横偏，起步至完全停止每一步均须 ≤5 mm。独立寻找首次满足整圈条件的 5 ms 正向越线点，从该点开始每一步距起点半径须 ≤5 mm，末 4 s 每一步平面速度须 <5 mm/s。上级报告给出判据与传感器边界。','',
    '这五个静态电压点无法推导连续合格区间、实测电流、安全电源范围或动态负载下的行为。未建立电池电压、转换器、线路压降及舵机实测电压之间的映射。','',
    '## 复核','',
    '在本目录运行 `audit.py` 从原始记录复算，再运行 `report.py` 更新摘要。若需独立复现，在本目录同级新建一个空目录，复制 volts.py、bench.py、audit.py、report.py 后按顺序执行。bench.py 不覆盖现有结果。','',
    '```powershell',
    "$py = 'D:/资料/MicroDuck/07_本地仿真/.venv312/Scripts/python.exe'",
    '& $py -B bench.py',
    '& $py -B audit.py',
    '& $py -B report.py',
    '```',''])
(HOME/'README.md').write_text('\n'.join(lines),encoding='utf8')
with (HOME/'SHA256.txt').open('w',encoding='utf8') as out:
    for p in sorted(HOME.rglob('*')):
        if p.is_file() and p.name!='SHA256.txt':
            print(v.sha(p),p.relative_to(HOME).as_posix(),file=out)

