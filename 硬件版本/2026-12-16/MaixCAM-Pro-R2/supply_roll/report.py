"""Render the fixed test sheet from the saved 200 Hz data, never re-runs physics."""
from verify import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
S=2
W,H=1670,1210
ink='#15344a'; gray='#526b7c'; muted='#8b9eaa'; green='#007663'; blue='#265a9d'
bad='#b23922'; amber='#ae591c'; pale='#f0f4f7';white='#ffffff'
@lru_cache
def font(size,bold):
    return ImageFont.truetype('msyhbd.ttc' if bold else 'msyh.ttc',size*S)
def text(x,y,s,size=20,c=ink,bold=False,anchor='lm'):
    draw.text((round(S*x),round(S*y)),s,font=font(size,bold),fill=c,anchor=anchor)
def box(x,y,w,h,c,r=0):
    draw.rounded_rectangle((round(S*x),round(S*y),round(S*(x+w)),round(S*(y+h))),radius=r*S,fill=c)
def line(x,y,X,Y,c=muted,width=1):
    draw.line((round(S*x),round(S*y),round(S*X),round(S*Y)),fill=c,width=round(S*width))
def tracepath(row,suffix):
    loc=REFERENCE if row['group']=='original' else HOME/row['group']/'740'
    return loc/(row['key']+'.'+suffix)

def graphic(rows):
    global draw
    out=Image.new('RGB',(S*W,S*H),pale)
    draw=ImageDraw.Draw(out)
    held=rows[3:]
    accepted=sum(r['approved'] for r in held)
    text(55,56,'7.40 V  轮滑巡线与停车',41,ink,True)
    text(55,111,'原场地 7.318 m    /    JPEG 82 与惯性、关节测量噪声    /    75 Hz 整数指令随机延迟 5 或 10 ms',22,gray)
    text(1613,55,f'冻结留出    {accepted} / 4 通过',31,green if accepted==4 else bad,True,'rm')
    text(1614,109,'每 5 ms 取样，含收步与停车',20,gray,False,'rm')
    box(46,155,1578,325,white,19)
    text(79,198,'同一开发种子 914，仅调整前摆与抬腿幅度',26,ink,True)
    limit=30.
    for i,(r,name,c) in enumerate(zip(rows[:3],['原档','仅降前摆','前摆与抬腿均降低'],[bad,amber,green])):
        y=277+i*71
        text(81,y,name,22,c,True)
        text(319,y,f"{r['amp']:.3f} / {r['lift']:.3f} rad",20,gray)
        box(541,y-8,634,16,pale,6)
        box(541,y-8,634*r['peak_mm']/limit,16,c,6)
        text(1202,y,f"{r['peak_mm']:.3f} mm",22,c,True)
        text(1440,y,f"{r['crossing5_s']:.3f} s",21,ink,False)
    x=541+634*5/limit
    text(x,232,'5 mm',17,bad,True,'mm')
    box(x-1,247,2,204,bad)
    text(1202,228,'全程横向峰值',17,gray)
    text(1440,228,'正向过线',17,gray)
    box(46,500,1578,493,white,19)
    text(79,546,'独立留出，固定前摆 0.180 rad、抬腿 0.170 rad',26,ink,True)
    title=[(82,'种子'),(239,'全程最大横偏'),(430,'有符号横偏 · 红虚线为 ±5 mm'),(1121,'停车半径峰值'),(1327,'终点半径'),(1490,'过线时间')]
    for xx,s in title:text(xx,600,s,18,gray)
    for i,r in enumerate(held):
        yy=660+i*88
        c=green if r['approved'] else bad
        text(82,yy,str(r['seed']),22,c,True)
        text(239,yy,f"{r['peak_mm']:.3f} mm",22,c,True)
        with np.load(tracepath(r,'npz')) as a:
            tr=a['trace']
        X=430+650*tr[:,0]/tr[-1,0]
        cy=yy
        factor=min(5.6,36/max(abs(tr[:,4])))
        Y=cy-tr[:,4]*factor
        spans=np.flatnonzero(np.diff(np.r_[0,(abs(tr[:,1])>arena.HALF).astype(int),0])).reshape(-1,2)
        for u,vv in spans:
            box(X[u],yy-35,X[vv-1]-X[u],70,pale)
        line(430,yy,1080,yy)
        for a in (-1.,1.):
            for j in range(430,1077,10):
                line(j,yy+5*a*factor,j+5,yy+5*a*factor,bad,.8)
        draw.line(list(zip(np.rint(X*S).astype(int).tolist(),np.rint(Y*S).astype(int).tolist())),fill=blue,width=2)
        k=int(np.argmax(abs(tr[:,4])))
        box(X[k]-3,Y[k]-3,6,6,bad,3)
        for col,key,unit in [(1121,'postpeak_mm','mm'),(1327,'final_mm','mm'),(1490,'crossing5_s','s')]:
            text(col,yy,f"{r[key]:.3f} {unit}",20,ink)
    text(57,1035,'曲线为有符号横向偏差，灰色区间为弯道，红点为绝对值最大的采样点。各行从起步至停车，时间轴按各自总时长归一化。',21)
    text(57,1088,'从首个满足整圈条件的正向越线样本起，距起点的半径须始终 ≤ 5 mm，最后 4 秒的平面速度须始终小于 5 mm/s。',21)
    text(57,1140,'原 7.40 V FT 仿真模型。使用已知跑道及地砖几何，未连接硬件。开发记录和独立留出结果分开统计。',21,gray)
    out.resize((W,H),Image.Resampling.LANCZOS).save(HOME/'轮滑验证.png')

def summarize(rows):
    lock=read(f.LOCK)
    held=rows[3:]
    assert len(rows)==7 and all(r.get('group')=='holdout' for r in held)
    assert v.sha(f.LOCK)=='c46ad096a9881f25fe7de997246201e7d1c5360a15da72e153db72b7efc0f016'
    assert v.sha(HOME/'verify.py')=='14c61eae12758fa69f099808f9c04a500c762966e040fc0f9f702409fc18b9e1'
    assert (HOME/'volts.py').read_bytes()==(v.ROOT/'supply_trial/volts.py').read_bytes()
    def total(k):return sum(r[k] for r in held)
    def worst(k):return max(r[k] for r in held)
    def low(k):return min(r[k] for r in held)
    tally=dict(approved=total('approved'),complete=total('complete'),
        samples=total('samples'),frames=total('frames'),missed=total('missed'),
        packets=total('packets'),accepted_packets=total('accepted_packets'),
        max_lateral_mm=worst('peak_mm'),max_post_mm=worst('postpeak_mm'),max_final_mm=worst('final_mm'),
        max_last4_mm_s=worst('last4_mm_s'),exceed=total('excess_count'),
        max_lap_s=worst('crossing5_s'),min_lap_s=low('crossing5_s'),frozen_sha256=v.sha(f.LOCK))
    (HOME/'holdout_summary.json').write_text(json.dumps(tally,ensure_ascii=False,indent=2),encoding='utf8')
    lines=[
        '# 7.40 V 轮滑视觉巡线与停车',
        '',
        f"**独立留出通过 {total('approved')}/4，完成全圈 {total('complete')}/4。** 共 {total('samples'):,} 个 5 ms 物理样本，横向超限 {total('excess_count')} 个。最大横向偏差 {worst('peak_mm'):.6f} mm，首次达成全圈正向过线后距起点最大 {worst('postpeak_mm'):.6f} mm。最高终点半径 {worst('final_mm'):.6f} mm，末 4 秒速度峰值最高 {worst('last4_mm_s'):.6f} mm/s。只覆盖固定赛道与仿真模型，未验证硬件。",
        '',
        '[冻结设置](sealed.json) · [原始留出记录](holdout/740/) · [留出汇总](holdout_summary.json) · [逐组 CSV](audit.csv) · [详细复算](audit.json) · [文件校验](SHA256.txt)',
        '',
        '![原参数、两次开发与四次留出对照](轮滑验证.png)',
        '',
        '## 参数与代价',
        '',
        '原 6 V 轮滑档移到 7.40 V 后，前摆系数 0.220 rad、抬腿系数 0.219 rad 在开发种子 914 上于 21.380 s 首次超差，108.170 s 在弯道达到 12.273 mm。只降前摆至 0.180 rad 后峰值反增至 27.253 mm。再把抬腿系数降至 0.170 rad 后，峰值降到 3.833 mm。这三组均完成正向全圈，均能在过线后保持距起点 5 mm 内。',
        '',
        '原档的躯干滚转、俯仰绝对峰值为 2.363°、3.844°，新档为 1.364°、2.676°。新档在 914 上首次过线由 128.500 s 变为 280.945 s，平均前进速度约由 56.95 降至 26.05 mm/s。此次优先满足位置约束。没有单独验证保持前摆不变时降低抬腿的效果，也没有证据称该组合最优。',
        '',
        '冻结参数只改 `amp=.18` 与 `lift=.17`。沿用 5.5 Hz、相位 −0.92 rad、转向系数 1.0、位置窗口 30、减速系数 0.71、刹停门限 0.1 mm。可在独立 Python 进程中用 `dataclasses.replace(PLANS["mean"], amp=.18, lift=.17)` 构造新参数传入原队列控制器。归档文件名保留原入口 mean，执行参数以每组 JSON 的 `transport.settings` 和 `sealed.json` 为准。',
        '',
        '## 分组记录',
        '',
        '表内前 3 行使用相同的开发种子 914，不计入后 4 组留出。全程 RMS 包含起步、弯道、摆动、收步和停车，全程峰值和过线后半径分别判断。表中时间使用原生 5 ms 首次过线，CSV 的 original_lap_s 另存原 20 ms 判圈时间。',
        '',
        '| 组别 | 种子 | 物理点数 | 过线 s | 总时长 s | 全程峰值 mm | 全程 RMS mm | 超限点 | 过线后半径峰值 mm | 终点半径 mm | 末 4 s 峰速 mm/s | 通过 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for i,r in enumerate(rows):
        tag=['原档','仅降前摆','同时降低抬腿'][i] if i<3 else '冻结留出'
        path=tracepath(r,'json')
        link=v.Path(v.os.path.relpath(path,HOME)).as_posix()
        values=[tag,f"[{r['seed']}]({link})"]+[show(r.get(k)) for k in
            ('samples','crossing5_s','elapsed_s','peak_mm','rms_mm','excess_count','postpeak_mm','final_mm','last4_mm_s')]
        lines.append('| '+' | '.join(values+['通过' if r['approved'] else '未通过'])+' |')
    lines+=['','## 验证范围','',
        f"冻结于 {lock['at']}，SHA-256 为 `{v.sha(f.LOCK)}`，早于四次留出。单进程低优先级执行，各计算库限制为一个线程。留出累计处理 {total('frames'):,} 张图像，失配 {total('missed')} 张，发送 {total('packets'):,} 个 14 轴整数指令包，记录结束前到达 {total('accepted_packets'):,} 个。首包到达前保持初始站姿，末尾未到达的包不外推执行。没有根据留出结果重新选参。",
        '',
        '只使用本目录内的 [volts.py 副本](volts.py)，与 [来源](../supply_trial/volts.py) 逐字节一致。由 FT 工厂在创建时指定 7.40 V，按原 BAM 模型验证力矩边界。模型的 0.940051 N·m 为本次电压、参数与计算式对应的仿真限制，不是实测持续能力。赛道、坐标、质量、接触、轮子和时间步长未改动。',
        '',
        '定位沿用 [原视觉闭环](../vision_trial/README.md)，10 Hz 的 320 × 240 原生模拟 RGB 帧做 JPEG 质量 82 编码与解码，使用已知地砖与跑道几何估计位置和航向。每轴白噪声标准差为陀螺 0.003 rad/s、加速度 0.02 m/s²、四个头部编码器 0.0005 rad。程序不将仿真位置或真值过线信号反馈给步态控制。采图、退出检查和评分需要仿真状态。75 Hz 输出按 4096 格取整，独立随机源取测量种子加 982021，逐包延迟 5 或 10 ms，后者概率 20%。',
        '',
        '[独立计分脚本](verify.py) 核对数据指纹与每包时序，由实际目标角反算每个已执行整数位置，检查非到达时隙不出现跳变。按每 5 ms 原始躯干坐标反算无滤波横偏。全轨迹内首次满足 x 从负到非负、|y| 小于 0.25 m、绕航超过 2π − 0.48 rad、投影累计路程达到原整圈 7.317875658 m 的样本为过线点。通过须原判圈通过、全程绝对横偏峰值 ≤5 mm、该点至结束的平面半径峰值 ≤5 mm、末 4 秒任一步的平面速度 <5 mm/s。',
        '',
        '此结果没有覆盖接近上下限的电压、动态供电、不同相机、真实安装偏差、环境变化或系统性传感器偏置。不能从四组随机扰动推断实机合格率。',
        '',
        '## 复核与重跑',
        '',
        '在本目录按原仿真 Python 环境运行以下两条复算。它们只读取现有轨迹并重建表格与图形。',
        '',
        '```powershell',
        "$py = 'D:/资料/MicroDuck/07_本地仿真/.venv312/Scripts/python.exe'",
        '& $py -B verify.py',
        '& $py -B report.py',
        '```',
        '',
        '要重新仿真，在同级空目录放置本目录的 volts.py、run.py、verify.py、report.py，切换到该目录后按顺序执行。原有封存和结果不允许覆盖。以下只用于复现既有条件，种子此后均已公开。',
        '',
        '```powershell',
        '& $py -B volts.py freeze',
        '& $py -B run.py dev a18 914 amp=.18',
        '& $py -B run.py dev l17 914 amp=.18 lift=.17',
        '& $py -B run.py seal l17',
        '& $py -B run.py hold',
        '& $py -B verify.py',
        '```','']
    (HOME/'README.md').write_text('\n'.join(lines),encoding='utf8')
    graphic(rows)
    with (HOME/'SHA256.txt').open('w',encoding='utf8') as out:
        for p in sorted(HOME.rglob('*')):
            if p.is_file() and p.name!='SHA256.txt' and 'sensitivity' not in p.parts:
                print(v.sha(p),p.relative_to(HOME).as_posix(),file=out)
    print(tally)
if __name__=='__main__':summarize(collect())
