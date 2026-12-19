"""Reporting only. Consumes score and original pose archives."""
from audit import *
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache

S=2
W,H=1660,1130
ink='#193446';grey='#4e6575';green='#017a6c';red='#b03928';blue='#275699';paper='#eff3f7'
im=Image.new('RGB',(W*S,H*S),paper)
d=ImageDraw.Draw(im)
@lru_cache
def face(size,bold):
    return ImageFont.truetype('msyhbd.ttc' if bold else 'msyh.ttc',size*S)
def label(x,y,caption,size=20,bold=False,c=ink,anchor='lm'):
    d.text((round(x*S),round(y*S)),caption,fill=c,anchor=anchor,font=face(size,bold))
def box(x,y,w,h,c,r=0):
    d.rounded_rectangle((round(x*S),round(y*S),round((x+w)*S),round((y+h)*S)),radius=r*S,fill=c)
def line(x,y,X,Y,c=grey,width=1):
    d.line((round(x*S),round(y*S),round(X*S),round(Y*S)),fill=c,width=round(width*S))
def name(row):
    return ('步行' if row['form']=='walk' else '轮滑')+' · '+('已校' if row['case']=='calibrated' else '未校')
def plot(rows):
    label(52,53,'相机标定对 7.40 V 视觉巡线的影响',39,True)
    label(54,110,'同一种子 914    /    初值误差 +2 px、+0.10°、+1 mm    /    JPEG 解码码值 × 1.25',23,False,grey)
    label(1607,58,'动态闭环   ·   原 FT 仿真',25,True,grey,'rm')
    label(1607,111,'原赛道 7.318 m   ·   每 5 ms 一点',21,False,grey,'rm')
    rows=sorted(rows,key=lambda r:(r['form']!='walk',r['case']=='calibrated'))
    tmax=math.ceil(max(r['elapsed_s'] for r in rows)/60)*60
    ylim=5*math.ceil(max(r['peak_mm'] for r in rows)/5)
    for i,row in enumerate(rows):
        y=151+i*207
        color=green if row['approved'] else red
        box(48,y,1566,191,'#ffffff',15)
        label(83,y+43,name(row),26,True,ink)
        label(83,y+89,'横偏峰值  %.3f mm'%row['peak_mm'],21,True,color)
        status='通过' if row['approved'] else ('失锁' if row['reason']=='Camera lost' else '未通过')
        label(83,y+134,f"{status}   ·   {row['elapsed_s']:.3f} s",20,False,color)
        x0,x1,cy=382,1575,y+85
        with np.load(f.prefix(row['case'],row['form']).with_suffix('.npz')) as a:
            t,e=a['trace'][:,[0,4]].T
        X=x0+t/tmax*(x1-x0)
        Y=cy-66*e/ylim
        box(x0,cy-66*5/ylim,x1-x0,132*5/ylim,'#e3f3ee')
        for val in [ylim,0,-ylim]:
            loc=cy-66*val/ylim
            line(x0,loc,x1,loc,'#cfd9df')
            label(x0-12,loc,str(val),16,False,grey,'rm')
        for tm in range(0,tmax+1,60):
            xx=x0+(x1-x0)*tm/tmax
            label(xx,cy+82,f'{tm} s',16,False,grey,'mm')
        for v0 in (-5,5):
            yy=cy-66*v0/ylim
            for k in range(x0,x1-6,12):line(k,yy,k+6,yy,'#758f83',.8)
        d.line(list(zip(np.rint(X*S).astype(int),np.rint(Y*S).astype(int))),fill=color,width=2)
        j=np.argmax(abs(e))
        box(X[j]-4,Y[j]-4,8,8,color,4)
        if not row['complete']:
            line(X[-1],cy-60,X[-1],cy+60,red,1)
            if X[-1]<1390:label(X[-1]+12,cy-39,'记录终止',17,False,red)
    label(56,1011,'统一纵轴为有符号横向偏差（mm），浅绿带表示 ±5 mm。左侧秒数为仿真记录时长，提前终止不补点。',20)
    label(56,1053,'标定仅使用预先生成的独立点阵与灰阶卡。校正参数在起步前固定，未用任务真实位姿校正。',20,False,grey)
    label(56,1092,'本组按原视觉拒收规则、固定解码增益和已知几何运行。单次模拟对照，未验证实体摄像头与舵机。',20,False,grey)
    im.resize((W,H),Image.Resampling.LANCZOS).save(HOME/'动态标定对照.png')

def report_text(rows):
    frozen=read(HOME/'protocol.json')
    est=read(HOME/'estimated.json')
    corrected=[r for r in rows if r['case']=='calibrated']
    normal=[r for r in rows if r['case']=='uncalibrated']
    def sumx(data,key):return sum(r.get(key,0) for r in data)
    def link(row):return f"{row['case']}/740/{row['key']}.json"
    lines=[
        '# 7.40 V 双形态巡线的预校准动态对照',
        '',
        f"**未校正通过 {sumx(normal,'approved')}/2，预校正通过 {sumx(corrected,'approved')}/2。** 四次都由原 FT 模型的动作指令驱动。同一形态使用相同动作参数、开发种子 914、队列和视觉噪声设置。只比较这一组固定标定与亮度偏差，没有覆盖动态照明、机械漂移或真实硬件。",
        '',
        '[冻结条件](protocol.json) · [点阵与灰阶原图](fixture_only.npz) · [预校解](estimated.json) · [逐项数据](summary.csv) · [机读数据](summary.json) · [文件指纹](SHA256.txt) · [静态分析与额外拒收试验](../optical_guard/README.md)',
        '',
        '![预校对照与误差轨迹](动态标定对照.png)',
        '',
        '## 四次对照',
        '',
        '| 条件 | 物理点 | 过线 s | 记录时长 s | 绝对峰值 mm | RMS mm | 超限点 | 过线后半径峰值 mm | 终点半径 mm | 末 4 s 峰速 mm/s | 判定 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for row in rows:
        status={'Camera lost':'视觉失锁','verified':'通过','tracking_limit':'横偏超限','parking_limit':'停车超限'}.get(row['reason'],row['reason'])
        values=[f"[{name(row)}]({link(row)})"]+[show(row.get(k)) for k in ('samples','crossing5_s','elapsed_s','peak_mm','rms_mm','excess_count','postpeak_mm','final_mm','last4_mm_s')]+[status]
        lines.append('| '+' | '.join(values)+' |')
    lines+=['',
        '每行 RMS、峰值和超限点均覆盖本次全部原始采样，包括起步、摆动、弯道及已发生的收步、停车。未完成项只评分到真实中断点，空白停车字段不能解释为零。过线采用 5 ms 首个有效样本，同时要求原判圈通过。',
        '',
        '未校步行在 116.205 s 失去定位，沿中心线进度约 3.391 m。未校轮滑将 2,507 张图像全部判为可用，终止时沿线约 7.299 m，仍未满足正向过线条件。视觉输出可用标志本身不足以证明姿态准确。',
        '',
        '| 条件 | 图像数 | 丢失 | 通过原门但平面误差 >5 mm 的图像 | 原门放行位置最大误差 mm | 单步融合位置最大误差 mm | 抽存图像重解匹配 / 存档 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        values=[name(row)]+[show(row.get(k)) for k in ('frames','missed','raw_xy_bad','raw_xy_max','fused_xy_max')]
        values.append(f"{row['replayed_matches']} / {row['archived_frames']}")
        lines.append('| '+' | '.join(values)+' |')
    lines+=['',
        '视觉原始误差按 10 Hz 成功定位时刻的平面欧氏距离计算。融合位置误差对 200 Hz 输入帧计算。5 mm 定位误差仅作诊断，巡线验收使用真实物理轨迹的逐点横偏和过线后半径。图像落档后再比较实际坐标，未将真值送入标定和预校函数。',
        '',
        '## 预先固定的条件',
        '',
        f"- {frozen['frozen']} 冻结。协议 SHA-256 为 `{v.sha(HOME/'protocol.json')}`。输入偏差在运行前已选定为主点 +2 px、光轴俯仰 +0.10°、光心高度 +1 mm，同时对 JPEG 质量 82 解码结果施加 1.25 倍统一码值增益、量化并裁到 8 位。",
        '- 原相机投影、赛道和物理模型保持不变。误差施加于解码几何及图像码值，未更换镜头或模拟照度单位。未校组使用初值 161.5 px、0.10°、321 mm，增益不补偿。',
        f"- 先在独立夹具生成点阵与 96 级灰阶板，490 / 980 mm 两个工位拟合，680 mm 工位只验算。仅根据标定帧、工位几何、已知焦距与竖直主点估计。标定相机假设与任务场地使用相同针孔关系。预校值为主点 {est['cx']:.7f} px、俯仰补偿 {math.degrees(est['tilt']):.7f}°、光心高度 {est['height']*1000:.7f} mm、码值除数 {est['meter']:.7f}，独立工位 RMS 为 {est['hold_rms_px']:.5f} px。两形态共用同一份预校结果，运行中无在线校正。",
        '- 采用 [步行档](../supply_trial/frozen-walk.json) 和 [轮滑档](../supply_roll/sealed.json)，7.40 V 初始化，保持原 14 轴关节映射、75 Hz 的 4096 格整数指令，mix6 每包延迟 5 或 10 ms，后者概率 20%。模拟陀螺、加速度、四头部关节读数每轴白噪声标准差为 0.003 rad/s、0.02 m/s²、0.0005 rad。',
        '- 每次从默认站姿重新开始，真实位置只用于原图渲染、原有物理与退出判定及事后计分。姿态估计由当前图像、编码器和惯性反馈产生。计分不触发控制刹停。两组都保留原视觉门限，未引入静态评估的可选拒收规则。相同随机序列只保证同样的外加扰动设置，闭环产生的姿态和后续画面会随控制而分叉。',
        '',
        '## 独立复核与局限',
        '',
        '[audit.py](audit.py) 由保存的标靶和灰阶图重新计算校准参数，核对原始时间、坐标、每包发送与到达时隙、所有执行目标的整数格，以及每 90 帧抽存的图像链。主归档的 rgb 为原 JPEG 解码图，另存的 camera.npz 含施加增益的 after_gain 和实际输入解算器的 used、逐图光轴与先验。每张抽存且通过原门的图像重解后，与当时保存的位姿、特征和残差逐项比对。',
        '',
        '每个原生物理步长为 5 ms。沿用完整绕航大于 2π − 0.48 rad、正向跨过起点 x=0、|y| 小于 0.25 m、中心线累计投影路程达到原赛道 7.317875658 m 的判据。逐点横偏绝对最大 ≤5 mm，首次有效过线起半径始终 ≤5 mm，末 4 s 所有水平速度 <5 mm/s。额外保留原 20 ms 判圈。',
        '',
        '此实验使用一套固定增益和已知标靶，传感器与标定板共享理想针孔几何。预校并不能恢复饱和像素的信息。光照变化、黄昏与背光、滚转、光心平移、镜头畸变、零偏、长期漂移、安装重复性、计算时延和连续拒收后的停车安全仍需独立验证。这四次使用同一开发种子，不能并入独立留出统计。',
        '',
        '## 离线复现',
        '',
        '在本目录运行以下命令复算现有归档。若需重跑四组仿真，可复制本目录的 Python 文件到同级空目录，先执行 `& $py -B dynamic.py`，待全部结束后再复算。原封存与本次记录不覆盖。',
        '',
        '```powershell',
        "$py = 'D:/资料/MicroDuck/07_本地仿真/.venv312/Scripts/python.exe'",
        '& $py -B audit.py',
        '& $py -B report.py',
        '```','']
    (HOME/'README.md').write_text('\n'.join(lines),encoding='utf8')
    with (HOME/'SHA256.txt').open('w',encoding='utf8') as fp:
        for p in sorted(HOME.rglob('*')):
            if p.is_file() and p.name!='SHA256.txt':
                print(v.sha(p),p.relative_to(HOME).as_posix(),file=fp)
if __name__=='__main__':
    rows=read(HOME/'summary.json')
    plot(rows)
    report_text(rows)

