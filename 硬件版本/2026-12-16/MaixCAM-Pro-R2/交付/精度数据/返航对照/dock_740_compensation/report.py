"""Build only the offline review page from previously verified data."""
from pathlib import Path
import json,csv,sys
sys.dont_write_bytecode=True
from results import configure,HERE,ROOT
FORM={'walk':'步行','roll':'滑行'}
def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))
def name(r):
    gain='Kp 4' if r['mode']=='kp400' else {'first':'基线','noiseA':'噪声 A','noiseB':'噪声 B'}[r['trial']]
    return FORM[r['form']]+' · '+gain
def fmt(v):
    return '—' if v is None else f'{v:.3f}'
def chart(form,track=False):
    ymax=150 if track else 6
    def y(v):
        return 273-240*v/ymax
    output=['<svg viewBox="0 0 670 321" role="img" aria-label="误差随时间变化，红线表示五毫米">']
    for value in ((0,50,100,150) if track else (0,2,4,6)):
        output.append(f'<path d="M50 {y(value)} H648" stroke="#d6e0e5"/><text x="43" text-anchor="end" y="{y(value)+5}">{value}</text>')
    output.append(f'<path d="M50 {y(5)} H648" stroke="#ba3232" stroke-width="1.7"/>')
    lines=[('first','#077970')] if track else [('first','#077970'),('noiseA','#1f629b'),('noiseB','#9e541a')]
    for label,color in lines:
        path=ROOT/'ratio'/label/(form+('_mission_5ms.csv' if track else '_physics.csv'))
        field='track_abs_mm' if track else 'err_mm'
        flag='on_lap' if track else 'window'
        rows=[r for r in read(path) if r[flag]=='1']
        coords=' '.join(f'{50+598*i/(len(rows)-1):.2f},{y(float(v[field])):.2f}' for i,v in enumerate(rows))
        output.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{coords}"/>')
        length=float(rows[-1]['time_s']) if track else 4
    for i in range(5):
        text=f'{length*i/4:.2f}' if track else ('停稳' if i==2 else f'{i-2:+d}')
        output.append(f'<text x="{50+598*i/4}" text-anchor="middle" y="294">{text}</text>')
    label='从出发计时 s' if track else '相对停稳时刻 s'
    output.append(f'<text x="10" y="20">误差 mm</text><text x="350" y="316" text-anchor="middle">{label}</text></svg>')
    return ''.join(output)
def main():
    configure()
    meta=json.loads((HERE/'summary.json').read_bytes())
    out=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>7.40 V 比例补偿复核</title><style>
body{font:16px/1.68 system-ui,"Microsoft YaHei",sans-serif;max-width:1120px;margin:2rem auto;padding:0 1.3rem;color:#172e47}
small{color:#4c6e77}div{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:.43em .70em;border-bottom:1px solid #d8e3eb;text-align:right}th{background:#edf4f7}
th:first-child,td:first-child{text-align:left}a{color:#045b74}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,435px),1fr));gap:1.4em}
svg{width:100%;font-size:14px;fill:#314658}.green{color:#077970}.red{color:#ad4819}</style>
<small>7.40 V · 单核离线 FT 仿真 · 5 ms 物理步复核</small><h1>输入补偿后的巡线和返航</h1>
<p>保留原 Pilot 的视觉推理、BFS 与安全门槛。基线的仿真比例增益为 5 × 6.0 / 7.40，另测整数增益 4。末段精调额外假设有固定标志与外部定位设备。未验证真实固件是否支持该增益。</p>
<div><table><thead><tr><th>形态与条件</th><th>任务来源</th><th>接管</th><th>停稳</th><th>再过 2 s</th><th>四秒峰值</th><th>超限点</th><th>返航判定</th></tr></thead><tbody>''']
    for row in meta:
        case='完整任务' if row['live_pilot'] else '新定位噪声'
        verdict='通过' if row['demonstrated'] else ('未通过' if row['window_samples'] else row['message'])
        cls='green' if row['demonstrated'] else 'red'
        href=Path(row['source']).as_posix()
        out.append(f'<tr><td><a href="{href}">{name(row)}</a></td><td>{case}</td>')
        out.extend(f'<td>{fmt(row[k])}</td>' for k in ('entry_mm','physical_stop_mm','physical_plus2_mm','physical_peak_mm'))
        count='—' if row['window_samples'] is None else f'{row["over_5_count"]} / {row["window_samples"]}'
        if row['window_samples']:
            count=f'<a href="{href[:-5]}_physics.csv">{count}</a>'
        out.append(f'<td>{count}</td><td class="{cls}">{verdict}</td></tr>')
    out.append('''</tbody></table></div><p>距离均为 mm。附加定位重测沿用该形态基线在 7.40 V 下新生成的任务输入，重新求解所有精调动作。不能计为独立完成三次整圈。</p>
<h2>末段的物理误差</h2><p><b class="green">基线</b>　<b style="color:#1f629b">噪声 A</b>　<b style="color:#9e541a">噪声 B</b>　红色为 5 mm 限值。</p>''')
    for track in (False,True):
        if track:
            out.append('<h2>原 Pilot 巡线的横向偏差</h2><p>基线步行峰值 132.700 mm，滑行峰值 113.011 mm。两者均未满足全程 5 mm。巡线使用不同纵轴刻度。</p>')
        out.append('<section>')
        for form,title in FORM.items():
            raw='mission_5ms' if track else 'physics'
            out.append(f'<article><a href="runs/ratio/first/{form}_{raw}.csv">{title} · 逐步数据</a>{chart(form,track)}</article>')
        out.append('</section>')
    out.append('''<p><a href="说明.md">数据来源与限制</a> · <a href="summary.csv">汇总表</a> · <a href="../dock_740/说明.md">原增益失稳记录</a></p></html>''')
    (HERE/'复核.html').write_text('\n'.join(out),encoding='utf8')
if __name__=='__main__':
    main()

