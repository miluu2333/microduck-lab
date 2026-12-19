"""Recalculate errors from raw coordinates, not the planner's displayed numbers."""
from pathlib import Path
import csv
import math
import json

HERE=Path(__file__).resolve().parent
SCENES={
    '':'原终点', '_later':'延后 0.74 s', '_stream':'连续物理步', '_left':'左转后',
    '_left_recovery':'左转后再对正','_right':'右转后','_noise':'偏置 (+0.25, −0.25)，σ 0.35',
    '_b1':'X 偏置 +1，σ 0.35','_b2':'X 偏置 +2，σ 0.35','_b4':'X 偏置 +4，σ 0.35',
    '_bias':'X 偏置 +8，σ 0.35','_n1':'无偏，σ 1','_n2':'无偏，σ 2',
}


def sample(key,label):
    record=json.loads((HERE/(key+'.json')).read_text(encoding='utf8'))
    with (HERE/(key+'.csv')).open(encoding='utf8') as file:
        rows=list(csv.DictReader(file))
    stamps=[float(r['time_s']) for r in rows]
    errors=[1000*math.hypot(float(r['x_m']),float(r['y_m'])) for r in rows]
    assert all(abs(float(r['err_mm'])-e)<1e-7 for r,e in zip(rows,errors))
    assert all(abs((b-a)-.02)<1.e-7 for a,b in zip(stamps,stamps[1:]))
    valid=record.get('after_mm',record.get('plus2_mm')) is not None
    if valid:
        assert len(errors)>=201 and abs(stamps[-1]-stamps[-201]-4)<1.e-7
        assert abs(errors[-101]-record['stop_mm'])<1e-7
        assert abs(errors[-1]-record.get('after_mm',record.get('plus2_mm')))<1e-7
    fallen=any(r['fallen']!='False' for r in rows)
    passed=bool(record['success'] and valid and max(errors[-201:])<=5. and not fallen)
    assert passed==record['success']
    if key.startswith('pilot_runs/'):
        first=next(i for i,row in enumerate(rows) if row['stage']=='search')
        start_mm=errors[first]
    else:
        start_mm=record['start_mm']
    m=dict(name=key,group=label,start_mm=start_mm,stop_mm=errors[-101] if valid else None,
           after_mm=errors[-1] if valid else None,peak_pre_mm=max(errors[-201:-100]) if valid else None,
           peak_post_mm=max(errors[-101:]) if valid else None,end_mm=errors[-1],
           fallen=fallen,passed=passed,rounds=len(record['plans']))
    return m,errors[-201:] if valid else []


def chart(traces):
    entries=[('physics_walk','原步行','#1A449E'),('physics_roll','原滑行','#0B7B68'),
             ('ft_walk','FT 步行','#7B3DB5'),('ft_roll','FT 滑行','#C26B00'),
             ('ft_walk_bias','FT 步行 +8 mm','#CF4349'),('ft_roll_bias','FT 滑行 +8 mm','#882D46')]
    c=['<svg viewBox="0 0 940 350" role="img" aria-label="停车前后四秒逐帧位置误差">']
    for v in range(0,11):
        y=292-26*v
        c.append(f'<path d="M50 {y}h670" stroke="#d6dfe8"/><text x="36" y="{y+4}" text-anchor="end">{v}</text>')
    for t in (-2,-1,0,1,2):
        x=385+167.5*t
        c.append(f'<path d="M{x} 32v260" stroke="#abbccc" stroke-dasharray="4 4"/>'
                 f'<text x="{x}" y="318" text-anchor="middle">{t:+d} s</text>')
    c.append('<path d="M50 162h670" stroke="#d33949" stroke-width="1.7" stroke-dasharray="6 5"/>'
             '<text x="655" y="156" fill="#d33949">5 mm</text><text x="8" y="16">mm</text>')
    for i,(key,label,color) in enumerate(entries):
        trace=traces[key]
        if not trace:continue
        assert max(trace)<=10.,'Increase the displayed range'
        coords=' '.join(f'{50+3.35*j:.2f},{292-26*v:.3f}' for j,v in enumerate(trace))
        c.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.0"/>'
                 f'<path d="M742 {66+32*i}h24" stroke="{color}" stroke-width="3"/>'
                 f'<text x="777" y="{71+32*i}">{label}</text>')
    return ''.join(c)+'</svg>'


def fmt(value):
    return '—' if value is None else f'{value:.3f}'


def run():
    cases=[('pilot_runs/ft_walk','在线 · FT 步行'),('pilot_runs/ft_roll','在线 · FT 滑行'),
           ('physics_walk','原步行'),('physics_roll','原滑行')]
    for suffix,label in SCENES.items():
        for form,name in (('walk','步行'),('roll','滑行')):
            if suffix=='_left_recovery' and form=='walk':continue
            cases.append((f'ft_{form}{suffix}',f'FT {name} · {label}'))
    records=[]
    traces={}
    for key,label in cases:
        if not (HERE/(key+'.json')).exists():
            print('pending',key)
            continue
        row,traces[key]=sample(key,label)
        records.append(row)
    with (HERE/'summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>机背装配 · 返航误差</title><style>
    body{background:#f5f7fa;color:#132d44;font:15px/1.55 'Segoe UI','Microsoft YaHei',sans-serif;margin:0}
    main{max-width:1040px;margin:auto;padding:30px 3vw}h1{font-size:28px;margin:0}h2{font-size:18px}
    p{color:#496076;max-width:85ch}section{background:white;border:1px solid #dde6ed;border-radius:14px;padding:17px;margin:20px 0;overflow:auto}
    svg{width:100%;min-width:660px;font-size:13px}table{border-collapse:collapse;width:100%;white-space:nowrap}
    th,td{border-bottom:1px solid #e5ecf1;text-align:right;font-size:14px;padding:8px 10px;font-variant-numeric:tabular-nums}
    th:first-child,td:first-child{text-align:left}a{color:#194e76;text-underline-offset:3px}
    .pass{color:#007758}.fail{color:#b33143;font-weight:600}small{color:#5d6c7c}
    </style><main><h1>返航停车误差复核</h1>
    <p>MuJoCo / ONNX / BAM · 6 V · 50 Hz · 离线仿真</p>
    <p>用机身原点到出发点的平面直线距离计分。停车前两秒和后两秒共 201 个采样点必须全部在 5 mm 内，且不能摔倒。缺少完整观察窗时即使末帧很近，也判为未通过。</p>
    <section><h2>停车时刻对齐的四秒窗口</h2>"""+chart(traces)+"""
    <small>横轴 0 为停车判定时刻。两条红色曲线是带 8 mm 固定定位偏差的反例。纵轴为定位误差。</small></section>
    <h2>结果与原始记录</h2><p>点选试验查看逐帧 CSV。表内距离和定位噪声标准差 σ 的单位均为 mm。横线代表未完成验证。完整任务和局部压力试验分别列出，不合并计算成功率。</p>
    <section><table><thead><tr><th>试验</th><th>初差</th><th>停车</th><th>+2 秒</th><th>前 2 秒峰值</th><th>后 2 秒峰值</th><th>末帧</th><th>结果</th></tr></thead><tbody>"""
    for r in records:
        html+=f'<tr><td><a href="{r["name"]}.csv">{r["group"]}</a></td>'
        for field in ('start_mm','stop_mm','after_mm','peak_pre_mm','peak_post_mm','end_mm'):
            html+=f'<td>{fmt(r[field])}</td>'
        html+=('<td class="pass">通过' if r['passed'] else '<td class="fail">未通过')+'</td></tr>'
    html+='</tbody></table></section><p>本轮仅评价仿真位置。没有实测摄像头、执行器或安装公差。<a href="summary.csv">汇总 CSV</a> · <a href="说明.md">方法与限制</a></p></main></html>'
    (HERE/'复核.html').write_text(html,encoding='utf8')
    print('checked',len(records),'cases')


if __name__=='__main__':
    run()
