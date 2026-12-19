"""Offline R2 checks, Python 3.10+. Read-only. --csv sends current calculations to stdout."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
CSV = ROOT / '上电工况.csv'


def check(ok, what):
    if not ok:
        raise ValueError(what)


def read_csv(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def evaluate():
    parts = json.loads((ROOT/'sch-netlist.json').read_bytes())['components']
    devices = {d['props']['Designator']: d for d in parts.values()}
    pads = read_csv(ROOT/'全部焊盘.csv')
    seen = set()

    def item(ref, value=None, model=None):
        obj = devices[ref]
        pins = {k: p['net'] for k, p in obj['pinInfoMap'].items()}
        copper = [p for p in pads if p['位号'] == ref]
        check(copper and set(pins) == {p['脚号'] for p in copper}, ref+' pad set')
        for p in copper:
            check((pins[p['脚号']] or 'NC') == p['当前网络'], ref+'.'+p['脚号']+' net')
        if value is not None:
            check(obj['props']['Value'] == value, ref+' value')
        if model is not None:
            check(obj['props']['Manufacturer Part'] == model, ref+' model')
        seen.add(ref)
        return pins

    def two(ref, a, b, value=None, model=None):
        check(item(ref,value,model)=={'1':a,'2':b},ref+' terminals')

    def prop(ref,key,expected):
        check(devices[ref]['props'].get(key)==expected,ref+' '+key)

    def capacitance(net):
        # Nominal uF for all capacitors wired directly to ground.
        value=0.
        for ref,obj in devices.items():
            if not ref.startswith('C') or not ref[1:].isdigit():
                continue
            if {p['net'] for p in obj['pinInfoMap'].values()} != {net,'GND'}:
                continue
            item(ref)
            spec=obj['props']['Value']
            value+=float(spec[:-2])*{'uF':1.,'nF':.001,'pF':.000001}[spec[-2:]]
        return value

    raw='VBAT_3S'
    supply='VCC5V0_SYS'
    g='GND'
    check(item('J6',model='XT60PW-M')=={'1':g,'2':raw,'3':'','4':''},'J6')
    two('F4',raw,'VIN_AUX',model='0451003.MRL')
    two('CN16',supply,g)
    two('CN15','FAN_5V',g)
    two('R5','VIN_AUX','PWR_ON','100kΩ')
    two('R20',g,'EN_AUX','47kΩ')
    two('R7','SERVO_IO','DATA','0Ω')
    two('R17','SERVO_IO','MAIX_3V3','2kΩ')
    two('R2','MAIX_3V3','MAIX_SERVO_DIR_N','10kΩ')
    two('R1','TX_EN_N','MAIX_SERVO_DIR_N','100Ω')
    check(item('U7')=={'1':'PWR_ON','2':'EN_AUX','3':g},'U7')
    check(item('SW1')=={'1':'FAN_5V','2':supply,'3':''},'SW1')
    check(item('U1',model='SN74LVC2G241DCUR') ==
          {str(i):n for i,n in enumerate(
            ('TX_EN_N','SERVO_TX','SERVO_RX',g,'SERVO_IO','SERVO_IO','TX_EN_N','MAIX_3V3'),1)},'U1')
    for ref,pins in [('J2',('11','12')),('J7',('1','2'))]:
        check(all(item(ref)[p]=='MAIX_3V3' for p in pins),ref+' PMOD')
    u10=item('U10',model='SY8113BADC')
    check(u10['4']=='EN_AUX' and u10['5']=='VIN_AUX','auxiliary')
    two('L4',u10['6'],supply,'3.3uH')
    prop('L4','Rated Current','3.3A')
    prop('L4','DC Resistance (DCR)','87mΩ')
    prop('C19','Voltage Rated','6.3V')
    two('C2','+7V4_LEFT',g,'220uF')
    cin=capacitance('VIN_AUX')
    cap_up=[]
    cap_down=[]
    for i,side in enumerate(('LEFT','RIGHT','HEAD')):
        vin='VIN_'+side
        out='+7V4_'+side
        en='EN_'+side
        csp='CSP_'+side
        u=item(f'U{4+i}',model='NDP23A5QB')
        check(all(u[k]==net for k,net in [('6',vin),('16','FB_'+side),('17',csp),('18',out),
              ('19',en),('20',''),('21',g),('22',vin),('23','SW_'+side)]),side+' controller')
        two(f'F{1+i}',raw,vin,model='0451010.MRL')
        two(f'R{21+2*i}',en,supply,'1kΩ')
        two(f'R{22+2*i}',en,g,'1kΩ')
        two(f'R{27+i}',csp,out,'1.5mΩ')
        prop(f'R{27+i}','Tolerance','±1%')
        prop(f'R{27+i}','Power(Watts)','3W')
        two(f'J{3+i}',out,g)
        two(f'L{1+i}','SW_'+side,csp,'6.8uH','XAL1010-682MED')
        for name,spec in [('Tolerance','±20%'),('DC Resistance(DCR)','8.9mΩ'),('Current Rating','14A'),
                          ('Current - Saturation(Isat)','21.8A')]:
            prop(f'L{1+i}',name,spec)
        ref=('U9','U2','U3')[i]
        check(item(ref)=={'1':'DATA','2':'','3':g},ref+' isolated positive')
        cin+=capacitance(vin)
        cap_up.append(capacitance(csp))
        cap_down.append(capacitance(out))
    check(math.isclose(cin,812.4) and cap_down==[220.,0.,0.] and cap_up==[1002.2]*3,'capacitor totals')

    values=[['场景','指标','计算值','单位','口径与限制']]
    def record(topic,name,value,unit,note):
        values.append([topic,name,format(value,'.6f').rstrip('0').rstrip('.'),unit,note])

    vs=7.4
    aux=15.
    base=read_csv(ROOT/'电流预算.csv')
    for label,per in [('14静态',.020),('14空载运行上限',.210),('14额定',.9),
                      ('14单腿堵转其余额定',.9),('14堵转上限',2.2)]:
        area=[5*per,5*per,4*per]
        if label=='14单腿堵转其余额定':
            area[0]=11.
        watt=vs*sum(area)
        record(label,'舵机合计',sum(area),'A','左5、右5、头4。7.4 V 端')
        record(label,'舵机功率',watt,'W','不含辅助')
        for v,eta in [(12.6,.90),(10.,.90),(9.,.85)]:
            a=(watt+aux)/(v*eta)
            record(label,f'电池侧 {v:g} V / {eta:.0%}',a,'A','计入辅助预留 15 W，仅估算')
            if label in ('14额定','14堵转上限'):
                src=next(r for r in base if r['工况']==label)
                col=f'总输入A@{v:g}V{eta:.0%}'
                check(abs(float(src[col])-a)<.00051,label+col)
    record('辅助预留','5 V 侧等效输出',aux/5,'A','功率预算，未核定 U10、L4、连接器及铜箔温升')
    record('辅助预留','F4 侧估算输入',aux/(10*.90),'A','10 V / 90%')
    record('辅助预留','L4 直流铜损',.087*(aux/5)**2,'W','按网表 87 mΩ，不含纹波和温升')
    record('辅助预留','三路 EN 分压总负载',3*5/2000*1000,'mA','忽略 EN 内上拉和阻差')
    record('三路使能','EN 高电平',5/2,'V','理想 5 V，经 1 kΩ 和 1 kΩ 分压')
    record('三路使能','EN 关断端等效电阻，5 V 硬拉至地',500,'Ω','不适用于高阻关断')
    record('三路使能','EN 单路仅下臂使能上拉电流预算',.30/1000*1e6,'µA','0.30 V / 1 kΩ，未留误差，须实测')
    for bus in (3.3,5.):
        record('关机反供',f'DATA {bus:g} V 经 R17 的初始电流',bus/2000*1000,'mA','MAIX_3V3 初始 0 V，理想低源阻抗')

    record('热插','三路 VIN 与辅助输入合计',cin,'µF','F1–F4 后，不含线束、电池及外接电容')
    record('热插','12.6 V 充电电荷',cin*12.6/1000,'mC','从 0 V 充至 12.6 V')
    record('热插','12.6 V 电容储能',.5*cin*12.6**2/1000,'mJ','未计电感和电容偏压，非峰值电流')
    dt_ms=1.2
    def charging(uf):
        return uf*vs/(1000*dt_ms)
    record('同步启动','单路 CSP 电容',cap_up[0],'µF','采样电阻前')
    record('同步启动','单路 CSP 充电电流',charging(cap_up[0]),'A','典型 1.2 ms 线性上升至 7.4 V')
    record('同步启动','左腿 C2 额外充电电流',charging(cap_down[0]),'A','采样电阻后')
    total=charging(sum(cap_up)+sum(cap_down))
    record('同步启动','三路输出充电合计',total,'A','假设同步，不含舵机')
    record('同步启动','末端折算输入',total*vs/(10*.9),'A','三路同步，10 V / 90%，不含辅助和舵机')
    record('同步启动','全斜坡平均输入',total*vs/(2*10*.9),'A','能量法，含相同假设')
    for v in (7.4,7.82):
        record('回灌',f'单颗 1000 µF 从 {v:g} V 至 8.4 V 的增储能',
               .5*(8.4**2-v**2),'mJ','理想标称电容，不能作为允许回灌能量')

    low=.021/(.0015*1.01)
    high=.029/(.0015*.99)
    record('电流检测','折算静态门槛低边',low,'A','21 mV，1.5 mΩ +1%')
    record('电流检测','折算静态门槛高边',high,'A','29 mV，1.5 mΩ −1%')
    record('电流检测','11 A 采样压降',11*1.5,'mV','1.5 mΩ 标称')
    record('电流检测','11 A 采样功耗',11**2*.0015,'W','未含焊接与温升')
    ripple=vs*(1-vs/12.6)/(110000*6.8e-6*.8)
    record('电感余量','纹波峰峰值',ripple,'A','12.6 V→7.4 V，110 kHz、5.44 µH，理想 CCM')
    for load in (4.5,11.):
        record('电感余量',f'{load:g} A 电感峰值',load+ripple/2,'A','线性电感，未包含直流偏置引起的电感下降')
        record('电感余量',f'{load:g} A 电感铜损',(load**2+ripple**2/12)*.0089,'W','按网表 8.9 mΩ，不含磁芯损耗与热漂移')
        d=vs/12.6
        record('电容余量',f'{load:g} A 输入电容组 RMS',math.sqrt(load**2*d*(1-d)+d*ripple**2/12),'A',
               '理想 CCM，整组总纹波，无各电容分流保证')
        record('支路保护',f'{load:g} A 负载经对应输入保险',load*vs/(10*.9),'A','10 V / 90%，只计该路')
    record('电感余量','折算静态高边加半纹波',high+ripple/2,'A','仅作风险筛查，不可将此作为允许电流')
    return values,len(seen)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv',action='store_true',help='emit UTF-8 CSV to stdout')
    args=parser.parse_args()
    rows,n=evaluate()
    if args.csv:
        buf=io.StringIO(newline='')
        csv.writer(buf,lineterminator='\n').writerows(rows)
        sys.stdout.buffer.write(buf.getvalue().encode('utf-8'))
    else:
        with CSV.open(encoding='utf-8-sig',newline='') as f:
            check(list(csv.reader(f))==rows,'calculation CSV mismatch')
        print(f'PASS: {n} component records, {len(rows)-1} calculations. Offline only. Not a hardware release.')


if __name__=='__main__':
    main()

