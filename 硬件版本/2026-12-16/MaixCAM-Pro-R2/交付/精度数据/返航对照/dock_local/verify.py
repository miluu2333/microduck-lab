"""Independent readback. Recalculate measurement, timing and physical verdict from CSV only."""
import sys
sys.dont_write_bytecode=True
from bootstrap import HERE,PREC,configure,precision_env
import json, math, random, hashlib, csv

RUN=HERE/'runs'
FORMS=('walk','roll')
CASES=('fixed','blind','drift','zero')
LABEL={'walk':'步行','roll':'滑行','fixed':'固定 +8 mm','blind':'未知方向 8 mm',
       'drift':'固定 +8 mm 加漂移','zero':'零偏置对照'}

def check(condition,text):
    if not condition:
        raise ValueError(text)

def near(x,y):
    check(abs(x-y)<1e-8,f'{x} vs {y}')

def load(name):
    with (RUN/name).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(form,case):
    key=f'{form}_{case}'
    path=RUN/(key+'.json')
    data=json.loads(path.read_bytes())
    check(key==data['name'] and form==data['form'] and case==data['case'],'file mix-up')
    for name,sha in data['input_sha256'].items():
        paths=[HERE/name,PREC/name,precision_env.APP/name,precision_env.APP/'physics/ft_fit'/name]
        check(any(p.is_file() and digest(p)==sha for p in paths),f'source changed: {name}')
    p=load(key+'_physics.csv')
    c=load(key+'_control.csv')
    f=load(key+'_fixes.csv')
    a=data['assessment']
    ctl=data['controller']
    cfg=data['configuration']
    x0,y0=data['model']['initial_reference_m']
    check(len(f)==101+len(c) and len(p)==4*len(c)+1==a['physical_frames'],'lengths')
    check(len(c)==ctl['control_ticks'] and len(f)==data['sensor_count'],'counts')
    check(data['prefix']['prefix_valid'] and data['prefix']['prefix_max_abs_diff']<1e-8,'unmatched prefix')
    check(data['thread_limit']==1 and data['priority']=='IDLE_PRIORITY_CLASS','process settings')
    check(cfg['sigma_mm']==.35,'noise')
    if case=='zero':
        check(cfg['offset_mm']==[0.,0.],'zero offset')
    elif case=='blind':
        theta=random.Random(cfg['direction_seed']).uniform(-math.pi,math.pi)
        near(cfg['offset_mm'][0],8*math.cos(theta))
        near(cfg['offset_mm'][1],8*math.sin(theta))
    else:
        check(cfg['offset_mm']==[8.,0.],'paired offset')
    check(cfg['drift_mm_per_s']==([.1,-.08] if case=='drift' else [0.,0.]),'drift')
    center=[sum(float(row[k]) for row in f[:100])/100 for k in ('x','y')]
    for k,x in zip(('x','y'),center):
        near(data['home'][k],x)
    rng=random.Random(cfg['noise_seed'])
    residual=0.
    errfix=[]
    for j,row in enumerate(f):
        if j<100:
            t,x,y=(j-100)*.02,x0,y0
        else:
            phys=p[4*(j-100)]
            t,x,y=(float(phys[k]) for k in ('time_s','x_m','y_m'))
        near(t,float(row['t']))
        for k,bias,slope,base in zip(('x','y'),cfg['offset_mm'],cfg['drift_mm_per_s'],(x,y)):
            expected=bias+slope*max(t,0.)+rng.gauss(0.,cfg['sigma_mm'])
            residual=max(residual,abs((float(row[k])-base)*1000-expected))
        if j>=100:
            near(float(row['yaw_rad']),math.radians(round(math.degrees(float(phys['yaw_rad']))*10)/10))
            near(float(row['forward_m_s']),round(float(phys['forward_mm_s'])*10)/10000)
            err=1000*math.hypot(float(row['x'])-center[0],float(row['y'])-center[1])
            errfix.append(err)
            if j>100:
                prev=c[j-101]
                near(float(prev['time_s']),t)
                near(float(prev['forward_mm_s']),1000*float(row['forward_m_s']))
                near(float(prev['yaw_rad']),float(row['yaw_rad']))
                near(float(prev['measured_error_mm']),err)
                near(float(prev['x_observed_m']),float(row['x']))
                near(float(prev['y_observed_m']),float(row['y']))
    check(residual<1e-8,'sensor chain mismatch')
    allerr=[]
    for i,row in enumerate(p):
        near(float(row['time_s']),float(p[0]['time_s'])+i*.005)
        check(int(row['index'])==i,'physics index')
        err=1000*math.hypot(float(row['x_m'])-x0,float(row['y_m'])-y0)
        near(float(row['err_mm']),err)
        allerr.append(err)
    unsafe=sum(any(int(row[k]) for k in ('fallen','virtual_contact','warning')) for row in p)
    check(unsafe==a['terminal_unsafe_frames'],'alert mismatch')
    valid=len(c)>=200 and all(r['phase']=='validate' for r in c[-200:]) and ctl['zero_ticks']==200
    check(valid==a['window_complete'],'window mismatch')
    if valid:
        check(sum(int(row['window']) for row in p)==801,'not 801 timestamps')
        for j,row in enumerate(p[-801:]):
            near(float(row['relative_s']),(j-400)*.005)
        errors=allerr[-801:]
        peak=max(errors)
        near(peak,a['max_mm'])
        near(errors[400],a['stop_mm'])
        near(errors[-1],a['plus2_mm'])
        near(max(errfix[-201:]),ctl['max_mm'])
        over=sum(v>5 for v in errors)
        check(over==a['over_limit'],'outlier count')
        forward=abs(float(p[-1]['forward_mm_s']))
        passed=over==0 and unsafe==0 and forward<5
        check((max(errfix[-201:])<=5 and abs(float(c[-1]['forward_mm_s']))<5 and unsafe==0)==ctl['accepted'],'measured verdict')
    else:
        passed=False
    check(passed==a['truth_pass'] and (passed and ctl['accepted'])==a['demonstrated'],'truth verdict')
    pulses=[step['pulse'] for step in ctl['plans']]
    check(hashlib.sha256(json.dumps(pulses,sort_keys=True).encode()).hexdigest()==data['measured_actions_sha256'],'pulse digest')
    row=dict(name=key,form=form,case=case,noise_seed=cfg['noise_seed'],
             bx_mm=cfg['offset_mm'][0],by_mm=cfg['offset_mm'][1],
             startup_count=100,measured_home_x_mm=1000*center[0],measured_home_y_mm=1000*center[1],
             source_max_abs_error_mm=residual,measured_accept=ctl['accepted'],actions=len(ctl['plans']),
             measured_peak_mm=ctl['max_mm'],physical_idle_mm=a['idle_mm'],physical_stop_mm=a.get('stop_mm'),
             physical_plus2_mm=a.get('plus2_mm'),physical_peak_mm=a.get('max_mm'),
             after_stop_peak_drift_mm=a.get('max_relative_to_stop_mm'),
             peak_speed_mm_s=a.get('max_speed_mm_s'),over_limit=a.get('over_limit'),samples=a.get('window_samples'),
             truth_pass=passed,combined_pass=a['demonstrated'],priority=data['priority'],cpu=data['cpu'],
             wall_s=data['wall_s'],input_sha256=data['input_sha256'][f'ft_{form}_input.json'],
             pulses_sha256=data['measured_actions_sha256'],
             records_sha256={name:digest(RUN/(key+name)) for name in ('.json','_fixes.csv','_control.csv','_physics.csv')})
    return row,allerr[-801:] if valid else [],errfix[-201:] if valid else []

def plot(form,items):
    if not all(k in items and items[k][1] for k in ('fixed','blind','drift')):
        return ''
    top=max(7,math.ceil(max(max(max(v[1]),max(v[2])) for v in items.values())+1))
    def y(v):
        return 275-240*v/top
    def series(values,colour,width,dashed=False):
        pts=' '.join(f'{54+612*i/(len(values)-1):.2f},{y(val):.2f}' for i,val in enumerate(values))
        style='stroke-dasharray="8 4"' if dashed else ''
        return f'<polyline {style} fill="none" stroke-width="{width}" stroke="{colour}" points="{pts}"/>'
    lines=['<svg viewBox="0 0 690 321" role="img" aria-label="停稳前后四秒的位置误差">']
    for v in sorted(set([0,5,10 if top>10 else top,top])):
        color='#b33621' if v==5 else '#d6e1e6'
        lines.append(f'<path stroke="{color}" stroke-dasharray="5 3" d="M54 {y(v)}H666"/><text x="45" text-anchor="end" y="{y(v)+4}">{v}</text>')
    for k in range(5):
        x=54+153*k
        lines.append(f'<path stroke="#d6e1e6" d="M{x} 35V275"/><text x="{x}" text-anchor="middle" y="295">{k-2:+d}</text>')
    lines+=['<text x="8" y="19">误差 mm</text>','<text x="360" y="316" text-anchor="middle">相对于停稳时刻的时间 s</text>',
         series(items['drift'][2],'#9274c2',1.5),
         series(items['drift'][1],'#b45603',2.6),
         series(items['blind'][1],'#00659b',2.4),
         series(items['fixed'][1],'#007350',2.4,True),'</svg>']
    return ''.join(lines)

def make_report(rows,groups,paired):
    def f(v):
        return '未完成' if v is None else f'{v:.3f}'
    lines=['''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>同链定位返航复核</title><style>
body{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;margin:2rem auto;max-width:1120px;padding:0 1.3rem;color:#19364a}
small{color:#416a73}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
div{overflow:auto}td,th{padding:.45em .7em;border-bottom:1px solid #d9e2e9;text-align:right}
th{background:#e9f2f5}td:first-child,th:first-child{text-align:left}a{color:#006399}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,430px),1fr));gap:1.5em}
svg{width:100%;font-size:14px;fill:#344e62}.bad{color:#a2321a}.ok{color:#006347}</style>
<small>FT 动力学仿真 · 离线质检 · 仅考核返航位置</small><h1>以同一定位设备记录出发点</h1>
<p>从站姿重放已录制的 Pilot 与 BFS 输入，接管后重新求解精调动作。出发前采集 100 个静止定位样本，返航的精调控制器只接收同坐标系内的测量位置。评分单独读取真值。各轴采样噪声标准差均为 0.35 mm。</p>
<div><table><thead><tr><th>形态与条件</th><th>动作数</th><th>测量峰值</th><th>真值停稳</th><th>再过 2 s</th><th>真值峰值</th><th>超限点</th><th>控制器接受</th><th>真值判定</th></tr></thead><tbody>''']
    for r in rows:
        status='ok' if r['truth_pass'] else 'bad'
        verdict='通过' if r['truth_pass'] else '未通过'
        accepted='是' if r['measured_accept'] else '否'
        lines.append(f'<tr><td><a href="runs/{r["name"]}.json">{LABEL[r["form"]]} · {LABEL[r["case"]]}</a></td><td>{r["actions"]}</td>')
        lines.extend(f'<td>{f(r[k])}</td>' for k in ('measured_peak_mm','physical_stop_mm','physical_plus2_mm','physical_peak_mm'))
        lines.append(f'<td><a href="runs/{r["name"]}_physics.csv">{r["over_limit"]}/{r["samples"]}</a></td><td>{accepted}</td><td class="{status}">{verdict}</td></tr>')
    lines.append('''</tbody></table></div><p>表内距离均为 mm。真值以启动时机身自由关节的平面投影为原点。每次完整验证含 801 个 5 ms 采样点，控制器按 20 ms 测量一次。点开条件名可查计划，点开超限点可查物理记录。</p>
<h2>末段四秒的测量与真值</h2><p><b style="color:#007350">固定偏置真值（虚线）</b>　<b style="color:#00659b">未知方向真值</b>　<b style="color:#b45603">持续漂移真值</b>　<b style="color:#9274c2">持续漂移测量</b>　<span style="color:#b33621">5 mm 限值</span></p><section>''')
    for form,items in groups.items():
        lines.append('<article><strong>'+LABEL[form]+'</strong>'+plot(form,items)+'</article>')
    lines.append('</section><h2>配对检查</h2>')
    for r in paired:
        motion='精调全段物理轨迹的文件哈希一致' if r['physics_identical'] else '精调物理轨迹存在差异'
        action='所有动作参数完全一致' if r['pulses_identical'] else '动作参数存在差异'
        if len(r['pulse_differences'])==1:
            delta=r['pulse_differences'][0]
            if delta['key']=='wz':
                action=f"仅第 {delta['index']} 个动作的角速度相差 {abs(delta['difference']):.3g} rad/s"
        lines.append(f'<p>{LABEL[r["form"]]}的固定偏置与零偏置使用同一串噪声。{action}。{motion}。</p>')
    lines.append('''<p>漂移组从释放时刻起每秒在 x 增加 0.10 mm、在 y 减少 0.08 mm。测量链若随时间变化，出发前建立的家点会过期。仿真使用量化航向和前向速度、理想净空告警与同模型预测，计算时暂停仿真时钟。两种形态均未做硬件验收。</p>
<a href="summary.csv">逐组结果表</a> · <a href="summary.json">详细复核</a> · <a href="说明.md">方法与局限</a></html>''')
    (HERE/'复核.html').write_text('\n'.join(lines),encoding='utf8')

def main():
    configure()
    rows=[]
    groups={}
    pairs=[]
    for form in FORMS:
        group=groups[form]={}
        for case in CASES:
            report=group[case]=verify(form,case)
            rows.append(report[0])
            print(rows[-1]['name'],'5ms',rows[-1]['physical_peak_mm'],'measured',rows[-1]['measured_peak_mm'])
        a,b=(group[c][0] for c in ('fixed','zero'))
        check(a['noise_seed']==b['noise_seed'] and a['input_sha256']==b['input_sha256'],'unpaired experiment')
        xs,ys=([p['pulse'] for p in json.loads((RUN/(r['name']+'.json')).read_bytes())['controller']['plans']] for r in (a,b))
        differences=[]
        if len(xs)!=len(ys):
            differences.append(dict(key='step_count',difference=len(xs)-len(ys)))
        for i,(x,y) in enumerate(zip(xs,ys),1):
            for k in x:
                if x[k]!=y[k]:
                    differences.append(dict(index=i,key=k,fixed=x[k],zero=y[k],
                        difference=x[k]-y[k] if k!='kind' else None))
        pairs.append(dict(form=form,pulses_identical=a['pulses_sha256']==b['pulses_sha256'],pulse_differences=differences,
                         physics_identical=a['records_sha256']['_physics.csv']==b['records_sha256']['_physics.csv']))
    print(pairs)
    (HERE/'summary.json').write_text(json.dumps(dict(runs=rows,paired=pairs),allow_nan=False,indent=2),encoding='utf8')
    with (HERE/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=[k for k in rows[0] if k!='records_sha256'],extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    make_report(rows,groups,pairs)

if __name__=='__main__':
    main()

