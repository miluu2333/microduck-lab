"""Independent 5 ms scoring from recorded positions. Does not run a controller."""
import csv,math,json,sys
import frozen_run as f
from frozen_run import HERE,DEV,RESULTS,FORMS,SEEDS,q,digest
from common import np,arena,L
cfg=json.loads(f.CONFIG.read_text(encoding='utf8'))
pr=cfg['protocol']
fingerprint='9f582070dcfeb6d6002bc62784c79edcd74eb98aba0d0a89e7385e7919a01db4'
assert digest(f.CONFIG)==fingerprint
assert set(SEEDS).isdisjoint({193157,456791,735913,949687})

def audit(form,seed,where=RESULTS):
    key=f'queue_{FORMS[form]}_mix6_{seed}_fusion_jpeg_{form}'
    row=dict(key=key,form=form,seed=seed,complete=False,approved=False,reason='未完成')
    def p(suffix):return where/(key+'.'+suffix)
    if p('error').exists():
        row['reason']='执行异常，见 .error'
        return row
    if not all(p(ext).exists() for ext in ('json','npz','queue.csv')):return row
    if where==RESULTS:
        started=p('started').read_text().split()
        assert started[0]==fingerprint and started[1]>cfg['frozen_at']
    m=json.loads(p('json').read_text())
    tx=m['transport']
    assert m['form']==form and tx['plan']==FORMS[form] and seed==tx['seed']
    assert m['period']==20 and m['profile']=='standard' and m['options']==pr['options']
    assert tx['mode']=='mix6' and pr['paired_forms'][form]['params']==tx['settings']
    sent,received=np.loadtxt(p('queue.csv'),dtype=int,skiprows=1,delimiter=',',ndmin=2).T
    assert len(sent)==tx['packets'] and tx['max_quant_ticks']<=.5 and len(tx['ids'])==14
    np.testing.assert_array_equal(sent,(np.arange(len(sent))*200+74)//75)
    delay=1+(np.random.default_rng(seed+982021).random(len(sent))<.2).astype(int)
    np.testing.assert_array_equal(received-sent,delay)
    with np.load(p('npz')) as d:
        tr=d['trace']
        target=d['target_rad']
        assert target.shape==(len(tr)-1,14) and np.isfinite(target).all()
        applied=received[received<len(target)]
        # Before the first arrival the original neutral stance is held. Thereafter
        # every actual actuator setpoint must equal the last accepted packet.
        changed=np.flatnonzero(np.any(np.diff(target,axis=0)!=0,axis=1))+1
        assert np.isin(changed,applied).all()
        calibration=f.bench_act.tomllib.loads(f.bench_act.CAL.read_text(encoding='utf8'))['joints']
        motors=[j for j in calibration if (j['name'],j['id'])!=('mouth',34)]
        assert list(d['joint_names'])==[j['name'] for j in motors]
        assert tx['ids']==[j['id'] for j in motors]
        nominal=np.array([j['zero_raw'] for j in motors])
        sign=np.array([j['direction'] for j in motors])
        raw=nominal+target[applied]*sign*(4096/math.tau)
        np.testing.assert_allclose(raw,np.rint(raw),rtol=0,atol=1e-9)
        assert np.min(raw)>=0 and np.max(raw)<=4095
        row.update(accepted_packets=len(applied),changes=len(changed),
            neutral_steps=int(applied[0]),min_count=int(np.rint(raw.min())),max_count=int(np.rint(raw.max())))
        assert len(d['input_frame'])==len(tr)-1
        assert len(d['vision'])==m['located'] and len(d['vision'])+m['dropped']==m['processed']
        assert len(d['rgb'])==len(d['frame_step'])
    t,x,y,z,e,roll,pitch,yaw,vx,vy,r=tr.T
    assert t[0]==x[0]==y[0]==yaw[0]==0 and np.isfinite(tr).all()
    assert len(t)==m['samples']
    np.testing.assert_allclose(np.diff(t),.005,rtol=0,atol=1e-10)
    # Derive error and radius from coordinates, without recorded scorer fields.
    H,R=arena.HALF,arena.RADIUS
    lateral=1000*(np.hypot(np.maximum(abs(x)-H,0),y-R)-R)
    rad=np.hypot(x,y)*1000
    np.testing.assert_allclose(lateral,e,rtol=0,atol=1e-9)
    np.testing.assert_allclose(rad,r,rtol=0,atol=1e-9)
    # Search the ENTIRE trace at native 5 ms resolution, independent of 20 ms gate.
    arc=np.where(x>H,H+R*np.arctan2(x-H,R-y),
            np.where(x< -H,3*H+R*(np.arctan2(x+H,R-y)+math.tau),
            np.where(y>R,2*H+math.pi*R-x,x)))
    distance=np.unwrap(arc,period=L)
    winding=np.unwrap(yaw)
    candidates=np.flatnonzero((x[:-1]<0)&(x[1:]>=0)&(abs(y[1:])<.25)&
                 (winding[1:]>math.tau-.48)&(distance[1:]>=L-1e-10))+1
    peak=float(np.max(abs(lateral)))
    speed=1000*np.hypot(vx,vy)
    worst=float(speed[-801:].max()) if len(speed)>=801 else None
    excess=np.flatnonzero(np.abs(lateral)>5.)
    assert abs(peak-m['max_mm'])<1e-9 and len(excess)==m['exceed_samples']
    row.update(reason=m['reason'],complete=m['complete'],samples=len(t),elapsed_s=round(float(t[-1]),3),
            frames=m['processed'],missed=m['dropped'],packets=len(sent),delay_ms=float(np.mean(delay)*5),
            peak_mm=peak,peak_s=round(float(t[np.argmax(abs(lateral))]),3),
            rms_mm=float(np.sqrt(np.mean(lateral**2))),excess_count=len(excess),
            first_excess_s=round(float(t[excess[0]]),3) if len(excess) else None,
            original_lap_s=round(m['lap_seconds'],3) if m['complete'] else None,
            crossings=len(candidates),last4_mm_s=worst,final_mm=float(rad[-1]))
    if m['complete']:
        assert len(candidates)>0 and m['lap_samples']<=len(t)
        n=m['lap_samples']
        assert x[n-5]<0<=x[n-1] and distance[n-1]>=L-1e-10 and winding[n-1]>math.tau-.48
        assert abs(t[n-1]-m['lap_seconds'])<1e-9
    if len(candidates):
        i=int(candidates[0])
        bound=float(rad[i:].max())
        row.update(crossing_index=i,crossing5_s=round(float(t[i]),3),
              crossing_radius_mm=float(rad[i]),arc5_m=float(distance[i]),winding5_rad=float(winding[i]),
              lap5_rms_mm=float(np.sqrt(np.mean(lateral[:i+1]**2))),postpeak_mm=bound,
              postpeak_s=round(float(t[i+np.argmax(rad[i:])]),3),
              postexcess_count=int(np.sum(rad[i:]>5.)))
        row['approved']=bool(m['success'] and m['complete'] and peak<=5. and bound<=5.
                           and worst is not None and worst<5.)
        if not row['approved'] and m['success']:row['reason']='early_crossing_limit'
    assert not row['approved'] or tx['passed']
    if not row['complete'] and row['reason']=='no_crossing':row['reason']='未完成正向越线'
    return row

def show(x,nd=3):
    if x is None:return '—'
    if isinstance(x,float):return f'{x:.{nd}f}'
    return str(x)

def report(rows):
    forms={'walk':'步行','roll':'轮滑'}
    aggregate={}
    for key in forms:
        data=[r for r in rows if r['form']==key]
        def high(k):return max((r[k] for r in data if r.get(k) is not None),default=None)
        def count(k):return sum(r.get(k,0) for r in data)
        aggregate[key]=dict(cases=len(data),complete=count('complete'),passed=count('approved'),
            samples=count('samples'),frames=count('frames'),missed=count('missed'),packets=count('packets'),
            worst_mm=high('peak_mm'),postpeak_mm=high('postpeak_mm'),last4_mm_s=high('last4_mm_s'),
            final_mm=high('final_mm'),excess_count=count('excess_count'))
    output=dict(protocol_sha256=fingerprint,by_form=aggregate,rows=rows)
    validated=sum(r['approved'] for r in rows)
    total=sum(r.get('samples',0) for r in rows)
    crossed=sum(r['complete'] for r in rows)
    over=sum(r.get('excess_count',0) for r in rows)
    content=[
        '# FT 双形态视觉闭环独立留出复核',
        '',
        f'**{validated} / 8 组达到全部门槛，{crossed} / 8 组完成原赛道正向过线。** 共 {total:,} 个 5 ms 采样点，横向超限 {over:,} 点。结果仅覆盖原场地、原模型与这四组随机扰动，不表示硬件通过。开发用种子 914 已剔除。',
        '',
        '[冻结配置及源文件哈希](protocol.json) · [机器可读结果](summary.json) · [逐项 CSV](summary.csv) · [原始记录](runs/) · [冻结代码副本](frozen/) · [独立计分](inspect_runs.py) · [开发记录](../README.md)',
        '',
        '![四组配对种子实测，按种子与形态分列](独立留出验证.png)',
        '',
        '## 逐组复核',
        '',
        '| 形态 | 种子 | 物理点 | 首次过线 s | 结束 s | 全程峰值 mm | 全程 RMS mm | 超限点 | 过线后半径峰值 mm | 终点半径 mm | 末 4 s 峰速 mm/s | 结论 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for row in rows:
        link=f"[{row['seed']}](runs/{row['key']}.json)" if row.get('samples') else str(row['seed'])
        values=[forms[row['form']],link]+[show(row.get(k)) for k in
            ('samples','crossing5_s','elapsed_s','peak_mm','rms_mm','excess_count','postpeak_mm','final_mm','last4_mm_s')]
        values.append('通过' if row['approved'] else row['reason'])
        content.append('| '+' | '.join(values)+' |')
    content.extend(['','## 结果边界',''])
    for form,d in aggregate.items():
        content.append(f"- {forms[form]}通过 {d['passed']} / {d['cases']}。{d['samples']:,} 个物理采样点，{d['frames']:,} 帧 JPEG 图像，丢帧 {d['missed']}，{d['packets']:,} 个整数指令包。全程横向最大 {show(d['worst_mm'],6)} mm，过线后最大半径 {show(d['postpeak_mm'],6)} mm。")
    for row in rows:
        if not row['approved']:
            content.append(f"- {forms[row['form']]} {row['seed']} 未通过。原因 {row['reason']}。横向最早超限时刻 {show(row.get('first_excess_s'))} s，距起点超限点数 {show(row.get('postexcess_count'))}。")
    content.extend(['',
        '每次从原始静止姿态出发，采样到收步和停车结束。全程横偏是躯干水平坐标到最近中心线的有符号距离，按 5 ms 逐点取绝对最大，不做滤波、截尾或降采样。RMS 同样包括停车过程。超限点为横偏绝对值大于 5 mm 的点。',
        '',
        '独立计分遍历全部 5 ms 原始位置，寻找首个从 x < 0 到 x ≥ 0、|y| < 0.25 m、绕航超过 2π − 0.48 rad、投影累计路程至少 7.317875658 m 的样本。采用该点至结束每一步的平面半径 √(x²+y²) 最大值，不能用最后单点代替。同步保留原 20 ms 判圈结论。通过须原任务结束且有效过线、全程横向绝对峰值 ≤5 mm、过线起半径峰值 ≤5 mm、最后 4 秒所有平面速率 <5 mm/s。无过线、控制器退出、超时或异常全部计失败。',
        '',
        '## 冻结与复现',
        '',
        f"于 {cfg['frozen_at']} 冻结，协议 SHA-256 为 `{fingerprint}`。每圈启动前校验冻结内容，保留 .started 凭证。四个种子均不同于开发用种子、另一组伺服队列留出和其第二轮预留值。两个形态复用同一组四个种子，属于配对设计，不能把八次试验当作八个独立环境。没有用这些结果调参。",
        '',
        '复用开发组两形态各自原参数。原 10 Hz 场地 RGB 经 JPEG 82 编解码。陀螺、加速度、四个头部编码器的每轴高斯噪声标准差为 0.003 rad/s、0.02 m/s²、0.0005 rad。独立队列种子为测量种子加 982021，每个包以约 20% 的概率延迟 10 ms，否则延迟 5 ms。基于 14 轴原标称映射以 75 Hz 取整到 4096 格。计分脚本按种子逐笔复算实际队列延迟，检查每个发送时隙。首包到达前保持原站姿，随后逐个核对实际目标角更改时隙，反算所有已执行指令均落在整数格内。姿态反馈来自已知赛道几何下的像素与惯性估计，仿真位姿仅供图像生成和独立计分、退出判定使用。',
        '',
        '该组仅改变随机序列。没有验证未知场地、光照、系统性 IMU 漂移、实际相机标定误差、延迟累积、动态供电或总线通信。BLE、串口和舵机均未连接。',
        '',
        '在本目录中用原仿真 Python 环境执行以下命令，前两条校验既有归档并重新生成表格、图形与报告。实际重跑须为新结果选择一个空目录，避免覆盖既有证据。原有 .started 标记会阻止原地重复执行。每个进程都限制为单线程。',
        '',
        '```powershell',
        "$py = 'D:/资料/MicroDuck/07_本地仿真/.venv312/Scripts/python.exe'",
        '& $py -B frozen_run.py check',
        '& $py -B inspect_runs.py',
        '& $py -B -c "import frozen_run as f; f.RESULTS=f.HERE / \'replication\'; f.RESULTS.mkdir(exist_ok=False); f.run(\'walk\'); f.run(\'roll\')"',
        '```',''])
    from plot_holdout import chart
    chart(rows,HERE/'独立留出验证.png')
    (HERE/'README.md').write_text('\n'.join(content),encoding='utf8')
    (HERE/'summary.json').write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding='utf8')
    with (HERE/'summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    with (HERE/'SHA256.txt').open('w',encoding='utf8') as stream:
        for path in sorted(HERE.rglob('*')):
            if not path.is_file() or path.name=='SHA256.txt' or 'replication' in path.parts:continue
            print(digest(path),path.relative_to(HERE).as_posix(),file=stream)
    print(aggregate)

if __name__=='__main__':
    validate=f.verify()
    assert validate==fingerprint
    rows=[audit(form,seed) for form in FORMS for seed in SEEDS]
    for row in rows:
        print(row['form'],row['seed'],row['reason'],*[show(row.get(key),6) for key in ('peak_mm','postpeak_mm','final_mm','last4_mm_s')])
    if '--peek' not in sys.argv:report(rows)

