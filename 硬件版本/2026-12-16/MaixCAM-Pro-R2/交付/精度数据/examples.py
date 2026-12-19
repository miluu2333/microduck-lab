"""Only synthetic files. Rebuild examples locally with python -B examples.py."""
import csv
import json
import math
from pathlib import Path
from assess import digest, FIELDS, H, R, L, add, rotate

HERE=Path(__file__).resolve().parent
HZ=250
PER=1_000_000_000//HZ
SENSOR=1_234_500_000_000
CLOCK=4_567_800_000_000
SCALE=1.000012
ORIGIN=(1.4,-.2,.013)
OFFSET=(0.,0.,-.04)


def save(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


def calibration():
    return dict(source="synthetic",calibration_id="FAKE-001",sensor_id="offline-synthetic",
                fixture_id="fixture-1",rigid_body_id="R1",reference="trunk_base",
                track_m=dict(half=H,radius=R,width=.128),hz=HZ,
                position_U_mm=.3,speed_bound_m_s=.70,sync_bound_us=100,
                independent_reference=True,raw_unfiltered=True,
                sensor_anchor_ns=SENSOR,event_anchor_ns=CLOCK,clock_scale=SCALE,
                lab_to_track_wxyz=[1.,0.,0.,0.],lab_origin_in_track_m=list(ORIGIN),
                base_origin_in_marker_m=list(OFFSET),base_to_marker_wxyz=[1.,0.,0.,0.],
                evidence_file="",evidence_sha256="",verified_by="",uncertainty_basis="")


def centre(s):
    s=(s+H)%L-H
    if s<H:
        return s,0.,0.
    if s<H+math.pi*R:
        a=(s-H)/R
        return H+R*math.sin(a),R*(1-math.cos(a)),a
    if s<3*H+math.pi*R:
        return 2*H+math.pi*R-s,2*R,math.pi
    a=(s-3*H)/R
    return -H+R*math.sin(a),R*(1-math.cos(a)),a


def create_trial(root,k,form,fault=""):
    ident=f"{form}-{k+1:02d}"
    filename=ident+".csv"
    pre=HZ//10
    lap=30*HZ
    stop=lap+int(2.2*HZ)
    last=stop+int(2.2*HZ)
    frame0=(1+k)*100000
    delta=(1+k)*100_000_000_000
    with (root/filename).open("w",encoding="utf8",newline="") as file:
        w=csv.writer(file)
        w.writerow(FIELDS)
        for i in range(-pre,last+1):
            if fault=="gap" and i==1234:
                continue
            s=min(1.,max(0.,i/lap))*(L+.001)
            if fault=="partial":
                s*=.65
            x,y,angle=centre(s)
            sway=(.0007 if form=="walk" else .0003)*math.sin(i*.04)
            if fault=="wide":
                sway=.0065*math.sin(i*.04)
            if fault=="guard":
                sway=.0038*math.sin(i*.04)
            ramp=min(1.,max(0.,(lap-i)/HZ))
            sway=sway*ramp+(.0003*(k%3-1)+.00005*math.cos(i*.01))*(1.-ramp)
            x+=sway*math.sin(angle)
            y-=sway*math.cos(angle)
            if fault=="hold" and i>=stop:
                x+=.006*min((i-stop)/80.,1.)
            if fault=="spike" and i==1099:
                x,y=x+.006*math.sin(angle),y-.006*math.cos(angle)
            # A rotating marker fixture away from the trunk origin. Even in
            # the passing path its centroid moves by >5 mm relative to base.
            roll=.16*math.sin(i*.048)*ramp
            ca,sa=math.cos(angle/2),math.sin(angle/2)
            cr,sr=math.cos(roll/2),math.sin(roll/2)
            q=(ca*cr,ca*sr,sa*sr,sa*cr)
            dx,dy,dz=add(ORIGIN,rotate(q,OFFSET))
            marker=[x-dx,y-dy,.12-dz]
            row=[frame0+i,SENSOR+round((delta+i*PER)/SCALE),
                 *[round(t,11) for t in marker+list(q)],
                 int(not(fault=="lost" and i==692)),int(fault=="filled" and i==128),
                 int(fault=="fall" and i==191),0,
                 int(i>=lap+10 and not(fault=="command" and i==last))]
            if fault=="time" and i==100:
                row[1]-=PER+100
            if fault=="nan" and i==500:
                row[3]="nan"
            w.writerow(row)
    return dict(id=ident,form=form,csv=filename,sha256=digest(root/filename),
                first_frame=frame0-pre,last_frame=frame0+last,
                line_start_ns=CLOCK+delta,line_end_ns=CLOCK+delta+(lap+5)*PER,
                settled_ns=CLOCK+delta+stop*PER)


def demo(root):
    root.mkdir(exist_ok=True,parents=True)
    save(root/"calibration.json",calibration())
    base=dict(source="synthetic",calibration_file="calibration.json",
              calibration_sha256=digest(root/"calibration.json"))
    rows=[create_trial(root,k,"walk" if k<3 else "roll") for k in range(6)]
    save(root/"positive.json",dict(base,trials=rows))
    failed=[create_trial(root,k+6,"walk" if k<3 else "roll",f)
            for k,f in enumerate(("wide","guard","lost","gap","partial","hold"))]
    save(root/"negative.json",dict(base,trials=failed))


def templates():
    cfg=calibration()
    for key in list(cfg):
        if key not in ("track_m","reference"):
            cfg[key]=None
    cfg.update(source="measurement",independent_reference=False,raw_unfiltered=False)
    save(HERE/"calibration.template.json",cfg)
    rows=[dict(id=f"{f}-{i}",form=f,csv=f"{f}-{i}.csv",sha256=None,first_frame=None,last_frame=None,
               line_start_ns=None,line_end_ns=None,settled_ns=None)
          for f in ("walk","roll") for i in (1,2,3)]
    save(HERE/"campaign.template.json",dict(source="measurement",calibration_file="calibration.json",
                                           calibration_sha256=None,trials=rows))
    (HERE/"poses.template.csv").write_text(",".join(FIELDS)+"\n",encoding="utf8")


if __name__=="__main__":
    templates()
    demo(HERE/"examples")

