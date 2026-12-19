"""离线核验 R1 的接口，估算 R2 供电边界，仅读取已存快照。"""
from pathlib import Path
import json
import csv
import math
import hashlib

HERE = Path(__file__).resolve().parent
snapshot = HERE.parents[2] / "2026-12-15/EZDuck-NDP/PCB-layout/finish.json"
pcb = json.loads(snapshot.read_text(encoding="utf-8-sig"))
parts = {r["designator"]:r for r in pcb["components"]}


def pin(ref, num):
    return next(p for p in parts[ref]["pads"] if p["padNumber"] == str(num))


rows = []
for ix, (site, suffix) in enumerate((("U9","LEFT"), ("U2","RIGHT"), ("U3","HEAD"))):
    shunt = "R"+str(27+ix)
    net = "+7V4_" + suffix
    assert [pin(site,i)["net"] for i in (1,2,3)] == ["DATA",net,"GND"]
    assert pin(shunt,2)["net"] == net == pin("U"+str(4+ix),18)["net"]
    assert pin(shunt,1)["net"] == "CSP_"+suffix == pin("U"+str(4+ix),17)["net"]
    assert pin("F"+str(ix+1),1)["net"] == "VBAT_3S"
    rows.append([site,shunt+".2",net,"GND","DATA / NC / GND"])
assert [pin("J6",i)["net"] for i in (1,2)] == ["GND","VBAT_3S"]
with (HERE/"电流预算.csv").open("w",encoding="utf-8-sig",newline="") as out:
    writer=csv.writer(out)
    writer.writerow(["工况","左A","右A","头A","舵机W","总输入A@12.6V90%","总输入A@10V90%",
                     "总输入A@10V85%","总输入A@9V85%","总输入A@9V85%及7.82V输出同电流"])
    for name, a,b,c in [("14额定",4.5,4.5,3.6),("15额定",4.5,4.5,4.5),
                        ("单路上限堵转其余额定15",11,4.5,4.5),("三路6A",6,6,6),
                        ("14堵转上限",11,11,8.8),("15堵转上限",11,11,11)]:
        amps=a+b+c
        writer.writerow([name,a,b,c,round(amps*7.4,3)]+[round((vout*amps+15)/vin/eta,3)
                        for vin,eta,vout in [(12.6,.90,7.4),(10,.90,7.4),(10,.85,7.4),
                                             (9,.85,7.4),(9,.85,7.82)]])

def ripple(vin, vout, freq_kHz, l_uH):
    return vout*(1-vout/vin)*1000/(freq_kHz*l_uH)


ir = ripple(12.6,7.4,110,6.8*.8)
rho80 = .01724*(1+.00393*60)  # ohm mm²/m
checks = dict(snapshot_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(), r2_intent=rows,
    copper_layers=pcb["copperLayers"], R27_29_Vcs_equivalent_A=[21/1.515,25/1.5,29/1.485],
    ripple_pp_A_nominal=ripple(12.6,7.4,130,6.8), ripple_pp_A_lowL_lowF=ir,
    peak_A_at_11A=11+ir/2,
    est_inductor_dc_copper_loss_W_at_11A_25C=(121+ir**2/12)*.0089,
    rated_15_input_A_at_10V85pct=(13.5*7.4+15)/8.5,
    max_servo_sum_A_if_battery_14A=[(v*.85*14-15)/7.4 for v in (9,10,12.6)],
    capacitor_headroom_J_7V4_to_8V4=.5*.001*(8.4**2-7.4**2),
    illustrative_80C_loop_mohm=dict(
        lead16awg_150mm_each=rho80*300/1.31,
        pad4mm_35um_4mm_long_each=rho80*8/(4*.035),
        barrel2mm_20um_1p6mm_each=rho80*3.2/(math.pi*2*.020),
        pcb4mm_35um_20mm_long_each=rho80*40/(4*.035)))
(HERE/"核算.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(checks,ensure_ascii=False))

