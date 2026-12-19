"""Render the already-verified local files as one offline HTML page."""
import sys
sys.dont_write_bytecode=True
from paths import HERE,configure
from verify_anchor import OUT,FORMS,CASES,read
import json
NAMES={'walk':'步行','roll':'滑行','tracked':'使用固定标志','uncorrected':'不使用标志','occluded':'持续遮挡'}
def number(x):
    return '—' if x is None else f'{x:.3f}'

def chart(form):
    def px(v):
        return 283-16.5*v
    def points(case,measure=False):
        key=form+'_'+case
        path=OUT/(key+('_control.csv' if measure else '_physics.csv'))
        col='measured_error_mm' if measure else 'err_mm'
        count=201 if measure else 801
        values=read(path)[-count:]
        coords=' '.join(f'{56+611*i/(count-1):.2f},{px(float(r[col])):.2f}' for i,r in enumerate(values))
        opt='stroke-dasharray="6 3" stroke-width="1.3"' if measure else 'stroke-width="2.8"'
        color='#007066' if case=='tracked' else '#ad4819'
        return f'<polyline fill="none" stroke="{color}" {opt} points="{coords}"/>'
    svg=['<svg viewBox="0 0 692 340" role="img" aria-label="末段四秒的控制观测误差与物理评分">']
    for y in (0,5,10,15):
        colour='#b62f36' if y==5 else '#d6e2ec'
        svg.append(f'<path stroke="{colour}" d="M56 {px(y)} H667"/><text x="44" text-anchor="end" y="{px(y)+5}">{y}</text>')
    for i in range(5):
        x=56+611*i/4
        label='停稳' if i==2 else f'{i-2:+d}'
        svg.append(f'<path stroke="#d6e2ec" d="M{x} 35 V283"/><text x="{x}" y="306" text-anchor="middle">{label}</text>')
    svg.extend(['<text x="10" y="19">平面误差 mm</text>','<text x="353" y="330" text-anchor="middle">相对于停稳的时间 s</text>',
                points('uncorrected',True),points('tracked',True),points('uncorrected'),points('tracked'),'</svg>'])
    return ''.join(svg)

def main():
    configure()
    items=json.loads((HERE/'summary.json').read_bytes())
    out=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>固定标志与返航漂移</title><style>
body{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;max-width:1120px;margin:2rem auto;padding:0 1.3rem;color:#172e47}
small{color:#577176}div{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:.47em .75em;border-bottom:1px solid #d7e4ed;text-align:right}th{background:#edf4f7}
th:first-child,td:first-child{text-align:left}a{color:#045b74}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,435px),1fr));gap:1.5em}
svg{width:100%;font-size:14px;fill:#314658}.green{color:#007066}.red{color:#ad4819}.grey{color:#586477}
</style><small>单核离线 FT 仿真 · 同噪声配对 · 外部定位假设</small>
<h1>固定标志能否抵消定位漂移</h1>
<p>机身和场地标志共享坐标系的平移漂移，测量噪声独立。每次在家点采集 100 个静态位置，随后重放综合任务，重新执行返航精调。固定标志按 20 Hz 刷新，延迟 60 ms，仅使用已到达的 8 帧观测。</p>
<p><strong>使用外部标志后，两种形态的 801 个采样点均在 5 mm 内。</strong>不使用标志时，控制器也报告到达，但按仿真真值复核全部超限。外部定位系统是额外假设，本次未验证现有板卡或实机。</p>
<div><table><thead><tr><th>形态与条件</th><th>控制器</th><th>测量峰值</th><th>真值停稳</th><th>真值再过 2 s</th><th>真值峰值</th><th>超限点</th><th>物理判定</th></tr></thead><tbody>''']
    for r in items:
        key=r['name']
        ctrl='接受' if r['controller_accept'] else '超时拒收'
        val='通过' if r['truth_pass'] else ('未通过' if r['completion'] else '无完整窗口')
        count=str(r['truth_over_5mm'])+' / 801' if r['completion'] else '—'
        css={'通过':'green','未通过':'red','无完整窗口':'grey'}[val]
        out.append(f'<tr><td><a href="runs/{key}.json">{NAMES[r["form"]]} · {NAMES[r["case"]]}</a></td><td>{ctrl}</td>')
        out.extend(f'<td>{number(r[k])}</td>' for k in ('measured_peak_mm','truth_stop_mm','truth_plus2_mm','truth_peak_mm'))
        out.append(f'<td>{count}</td><td class="{css}">{val}</td></tr>')
    out.append('''</tbody></table></div><p>表内距离单位为 mm。每条完成轨迹有 201 个测量时刻和 801 个物理时刻。遮挡组没有完整停稳窗口。</p>
<h2>停稳前后各两秒</h2><p><b class="green">使用固定标志</b>　<b class="red">不使用标志</b>　实线为物理真值，虚线为控制器测量，红色水平线为 5 mm 限值。</p><section>''')
    for form in FORMS:
        out.append(f'<article><b>{NAMES[form]}</b>{chart(form)}</article>')
    out.append('''</section>
<h2>遮挡时的拒收</h2><p>接管 0.80 s 后遮挡固定标志。两组在遮挡开始后 140 ms 发现最新标志观测已过去 160 ms，超过 140 ms 限值，拒绝该次观测并中止模拟。程序保留最后动作产生的物理记录，没有估计故障后的实际刹停距离。</p>
<h2>原始数据</h2><div><table><thead><tr><th>条件</th><th>标志数据</th><th>机身测量</th><th>控制记录</th><th>物理评分</th></tr></thead><tbody>''')
    for item in items:
        out.append(f'<tr><td>{NAMES[item["form"]]} · {NAMES[item["case"]]}</td>')
        for key,label in (('anchor','标志包'),('fixes','原始与相对位置'),('control','20 ms 观测'),('physics','5 ms 真值')):
            out.append(f'<td><a href="runs/{item["name"]}_{key}.csv">{label}</a></td>')
        out.append('</tr>')
    out.append('''</tbody></table></div><p><a href="说明.md">模型、算法与限制</a> · <a href="summary.csv">汇总表</a> · <a href="summary.json">哈希及核验数据</a></p></html>''')
    (HERE/'复核.html').write_text('\n'.join(out),encoding='utf8')

if __name__=='__main__':
    main()

