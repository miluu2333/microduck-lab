"""Offline, strict inspection of externally measured MicroDuck laps and returns.

Standard library only. No estimator, device access, actuator output or fitting.
"""
import argparse
from bisect import bisect_right, bisect_left
from collections import Counter
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import sys

H, R = .51, .84
L = 4*H + math.tau*R
TOL = 5.0
REF = "trunk_base"
FIELDS = "frame,t_ns,mx_m,my_m,mz_m,qw,qx,qy,qz,tracked,filled,fallen,contact,zero_cmd".split(",")
WINDOW_NS = 2_000_000_000
MIN_TRIALS = 3


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(x):
    require(type(x) in (int,float,str) and math.isfinite(float(x)), "non-finite number")
    return float(x)


def integer(x):
    require(type(x) in (int,str) and str(x).isdigit(), "expected integer")
    return int(x)


def vector(raw,n):
    require(isinstance(raw,list) and len(raw)==n,"invalid vector")
    return tuple(map(number,raw))


def unit(raw):
    v=vector(raw,4)
    size=math.hypot(*v)
    require(abs(size-1)<1e-4,"invalid quaternion")
    return tuple(x/size for x in v)


def rotate(q,p):
    w,x,y,z=q
    a,b,c=p
    tx,ty,tz=2*(y*c-z*b),2*(z*a-x*c),2*(x*b-y*a)
    return (a+w*tx+y*tz-z*ty,b+w*ty+z*tx-x*tz,c+w*tz+x*ty-y*tx)


def add(p,r):
    return tuple(a+b for a,b in zip(p,r))


def track(x,y):
    """Signed distance to capsule centreline, plus CCW arclength modulo L."""
    d=math.hypot(max(abs(x)-H,0), y-R)-R
    if x>H:
        u=H+R*math.atan2(x-H,R-y)
    elif x<-H:
        u=3*H+R*(math.atan2(x+H,R-y)+math.tau)
    elif y>R:
        u=2*H+math.pi*R-x
    else:
        u=x
    return 1000*d,u%L


def calibrated(c):
    require(c["reference"]==REF and c["track_m"]=={"radius":R,"half":H,"width":.128},
            "track or physical reference differs from protocol")
    hz=number(c["hz"])
    u=number(c["position_U_mm"])
    sync=number(c["sync_bound_us"])
    vmax=number(c["speed_bound_m_s"])
    scale=number(c["clock_scale"])
    require(200<=hz<=20000 and u>0 and sync>0 and vmax>0 and .99<scale<1.01,
            "unsupported rate, nonpositive bounds, or invalid clock")
    for name in ("calibration_id","sensor_id","fixture_id","rigid_body_id"):
        require(isinstance(c[name],str) and c[name].strip(),"missing "+name)
    require(c["independent_reference"] is True and c["raw_unfiltered"] is True,
            "independent raw data required")
    return dict(hz=hz,u=u,sync=sync*1e-6,vmax=vmax,scale=scale,
                s0=integer(c["sensor_anchor_ns"]),t0=integer(c["event_anchor_ns"]),
                rot=unit(c["lab_to_track_wxyz"]),offset=vector(c["lab_origin_in_track_m"],3),
                lever=vector(c["base_origin_in_marker_m"],3),body=unit(c["base_to_marker_wxyz"]))


def geometry(row,c):
    marker=tuple(number(row[k]) for k in FIELDS[2:5])
    q=unit([row[k] for k in FIELDS[5:9]])
    point=add(rotate(c["rot"],add(marker,rotate(q,c["lever"]))),c["offset"])
    def axis(v):
        return rotate(c["rot"],rotate(q,rotate(c["body"],v)))
    forward=axis((1.,0.,0.))
    require(math.hypot(*forward[:2])>.1,"heading undefined")
    return point,math.atan2(forward[1],forward[0]),axis((0.,0.,1.))[2]


def classify(run,c,root,log):
    bad=Counter()
    trial=run['id']
    def reject(code,line="",detail=""):
        bad[code]+=1
        log.writerow([trial,line,code,detail])
    source=root/run["csv"]
    file_hash=digest(source)
    if file_hash!=run["sha256"]:
        reject("csv_hash_mismatch")
    start,end,stop=(integer(run[k]) for k in ("line_start_ns","line_end_ns","settled_ns"))
    require(start<end<=stop-WINDOW_NS,"invalid event order")
    pad=math.ceil(c["sync"]*1e9)
    rows=[]
    lost=filled=missing=invalid=0
    longest=0.
    max_observed_speed=0.
    previous=None
    expected=integer(run["first_frame"])
    last=integer(run["last_frame"])
    require(last>expected,"bad frame range")
    with source.open("r",encoding="utf-8-sig",newline="") as f:
        reader=csv.reader(f,strict=True)
        require(next(reader,None)==FIELDS,"header or units differ from template")
        for line,cells in enumerate(reader,2):
            try:
                require(len(cells)==len(FIELDS),"bad column count")
                row=dict(zip(FIELDS,cells))
                k=integer(row["frame"])
                ns=integer(row["t_ns"])
                t=c["t0"]+round((ns-c["s0"])*c["scale"])
                if k!=expected:
                    missing+=max(0,k-expected)
                    reject("frame_gap_or_reorder",line,f"expected {expected}, got {k}")
                expected=k+1
                require(all(v in ("0","1") for v in cells[9:]),"invalid status flag")
                tracked,interpolated,fallen,contact,zero=map(int,cells[9:])
                if not tracked:
                    lost+=1
                    reject("lost",line)
                if interpolated:
                    filled+=1
                    reject("filled",line)
                if fallen or contact:
                    reject("fallen_or_contact",line)
                if t>=stop-WINDOW_NS-pad and not zero:
                    reject("nonzero_command_in_hold",line)
                if not tracked or interpolated:
                    continue
                point,yaw,up=geometry(row,c)
                x,y,z=point
                if up<.5 or z<.075:
                    reject("implausible_stance",line)
                if previous is not None:
                    dt=(t-previous["t"])*1e-9
                    require(dt>0,"non-increasing clock")
                    longest=max(longest,dt)
                    if not .75/c["hz"]<=dt<=1.25/c["hz"]:
                        reject("period_out_of_bounds",line,dt)
                    ds=math.dist((x,y),previous["p"])
                    max_observed_speed=max(max_observed_speed,ds/dt)
                    if ds>c["vmax"]*(dt+2*c["sync"])+2*c["u"]*.001:
                        reject("speed_bound_contradicted",line,ds/dt)
                    if abs(math.remainder(yaw-previous["yaw"],math.tau))>.5:
                        reject("orientation_jump",line)
                e,s=track(x,y)
                previous=dict(line=line,idx=k,t=t,p=(x,y),yaw=yaw,s=s,line_mm=e,home_mm=math.hypot(x,y)*1000)
                rows.append(previous)
            except (ValueError,OverflowError,TypeError) as exc:
                invalid+=1
                reject("invalid_raw_row",line,str(exc))
    if expected!=last+1:
        missing+=max(0,last+1-expected)
        reject("capture_end_mismatch")
    times=[r["t"] for r in rows]
    if len(times)<2 or times[0]>start-pad or times[-1]<stop+WINDOW_NS+pad:
        reject("incomplete_time_coverage")
    result=dict(id=trial,form=run["form"],sha256=file_hash,valid_poses=len(rows),
                lost=lost,filled=filled,invalid=invalid,missing=missing,
                max_gap_ms=1000*longest,max_observed_speed_m_s=max_observed_speed,
                issues=bad,line_complete=False,accepted=False)
    if len(rows)<2:
        return result

    def window(a,b):
        # Include an actual frame on each side of uncertain event boundaries.
        return rows[max(0,bisect_right(times,a-pad)-1):bisect_left(times,b+pad)+1]

    def summary(data,field,name,limit=True,mult=1.):
        if not data:
            reject(name+"_empty")
            return None
        pk=max(data,key=lambda r:abs(r[field]))
        peak=abs(pk[field])
        over=0
        gaps=[(b["t"]-a["t"])*1e-9 for a,b in zip(data,data[1:])]
        gap=max(gaps,default=0.)
        guard=mult*(c["u"]+1000*c["vmax"]*(gap/2+c["sync"]))
        for sample in data:
            if abs(sample[field])>TOL:
                over+=1
                if limit:
                    reject(name+"_over_5mm",sample["line"],sample[field])
        if limit and peak+guard>TOL:
            reject(name+"_guard_band",pk["line"],peak+guard)
        return dict(count=len(data),peak_mm=peak,signed_peak_mm=pk[field],
                    peak_frame=pk["idx"],peak_at_s=(pk["t"]-start)/1.e9,
                    over_5mm=over,guard_mm=guard,upper_mm=peak+guard,
                    rms_mm=math.sqrt(sum(r[field]**2 for r in data)/len(data)),
                    within_limit=(peak+guard<=TOL) if limit else None)

    line=window(start,end)
    if len(line)<2:
        reject("line_missing")
        return result
    result["line"]=summary(line,"line_mm","line")
    if line[0]["home_mm"]+c["u"]+c["vmax"]*abs(line[0]["t"]-start)*1e-6>TOL:
        reject("wrong_launch",line[0]["line"])
    progress=winding=best=0.
    crossed=None
    for a,b in zip(line,line[1:]):
        progress+=math.remainder(b["s"]-a["s"],L)
        winding+=math.remainder(b["yaw"]-a["yaw"],math.tau)
        best=max(best,progress)
        if (crossed is None and a["p"][0]<0<=b["p"][0] and abs(b["p"][1])<.25
            and b["t"]<=end-pad and progress>=L-1e-9 and winding>=math.tau-.48):
            crossed=b["idx"]
    result.update(progress_m=progress,best_progress_m=best,progress_percent=100*progress/L,
                  heading_winding_rad=winding,first_finish_frame=crossed,
                  line_complete=crossed is not None and progress>=L-1e-9)
    if not result["line_complete"]:
        reject("incomplete_lap")
    stay=window(stop-WINDOW_NS,stop+WINDOW_NS)
    if len(stay)<2 or not times[0]<=stop<=times[-1]:
        reject("no_stop_observation")
        return result
    anchor=min(stay,key=lambda r:abs(r["t"]-stop))
    hold=window(stop,stop+WINDOW_NS)
    tail=rows[max(0,bisect_right(times,stop-pad)-1):]
    for r in tail:
        r["drift_mm"]=math.dist(r["p"],anchor["p"])*1000
    result["return_route"]=summary(window(end,stop-WINDOW_NS),"home_mm","approach",False)
    result["settling"]=summary(window(stop-WINDOW_NS,stop),"home_mm","settling")
    result["hold"]=summary(hold,"home_mm","hold")
    result["post_stop_all"]=summary(tail,"home_mm","post_stop_all")
    result["stop_xy_mm"]=[1000*x for x in anchor["p"]]
    result["stop_mm"]=anchor["home_mm"]
    result["plus2_mm"]=min(hold,key=lambda r:abs(r["t"]-stop-WINDOW_NS))["home_mm"]
    result["post_stop_drift"]=summary(tail,"drift_mm","drift",True,2.)
    result["accepted"]=not bad
    return result


def evaluate(path,out):
    root=path.resolve().parent
    require(out.resolve()!=root,"select a separate output folder")
    out.mkdir(parents=True,exist_ok=True)
    report={"protocol":"trunk-v1","threshold_mm":TOL,"lap_length_m":L,
            "campaign_sha256":digest(path),"trials":[],"repeatability":{},
            "violations":[],"hardware_accepted":False,"criteria_met":False}
    problems=report["violations"]
    with (out/"exceptions.csv").open("w",encoding="utf-8-sig",newline="") as file:
        log=csv.writer(file)
        log.writerow(["run_id","raw_csv_row","reason","value_or_detail"])
        try:
            cfg=json.loads(path.read_text(encoding="utf-8-sig"))
            kind=cfg["source"]
            require(kind in ("measurement","synthetic"),"declare measurement or synthetic")
            report["source"]=kind
            calibration=root/cfg["calibration_file"]
            report["calibration_sha256"]=digest(calibration)
            require(report["calibration_sha256"]==cfg["calibration_sha256"],"calibration hash mismatch")
            raw=json.loads(calibration.read_text(encoding="utf-8-sig"))
            if kind=="measurement":
                require(raw["source"]=="measurement","synthetic calibration forbidden")
                proof=root/raw["evidence_file"]
                require(proof.is_file() and proof.stat().st_size>0 and digest(proof)==raw["evidence_sha256"],
                        "independent calibration evidence missing or mismatched")
                require(raw["verified_by"].strip() and raw["uncertainty_basis"].strip(),
                        "missing calibration signoff")
            c=calibrated(raw)
            trials=cfg["trials"]
            require(isinstance(trials,list) and trials,"pre-registered trials required")
            ids=set()
            hashes=set()
            for run in trials:
                try:
                    require(run["form"] in ("roll","walk") and isinstance(run["id"],str)
                            and run["id"].strip() and run["id"] not in ids,"invalid form or duplicate id")
                    ids.add(run["id"])
                    result=classify(run,c,root,log)
                    if result["sha256"] in hashes:
                        result["accepted"]=False
                        result["issues"]["duplicate_capture"]+=1
                        log.writerow([run["id"],"","duplicate_capture",""])
                    hashes.add(result["sha256"])
                    report["trials"].append(result)
                except (KeyError,ValueError,OSError,OverflowError,TypeError,csv.Error) as exc:
                    label=run.get("id","?") if isinstance(run,dict) else "?"
                    log.writerow([label,"","invalid_trial",str(exc)])
                    problems.append("invalid trial "+str(label))
                    report["trials"].append(dict(id=label,accepted=False,error=str(exc)))
            for form in ("walk","roll"):
                runs=[r for r in report["trials"] if r.get("form")==form]
                points=[r["stop_xy_mm"] for r in runs if "stop_xy_mm" in r]
                peaks=[r["line"]["peak_mm"] for r in runs if r.get("line")]
                diameter=max((math.dist(a,b) for a,b in itertools.combinations(points,2)),default=None)
                summary=dict(runs=len(runs),passed=sum(r["accepted"] for r in runs),
                             available_stop_positions=len(points),stop_diameter_mm=diameter,
                             worst_lap_mm=max(peaks,default=None),
                             lap_peak_sd_mm=statistics.stdev(peaks) if len(peaks)>1 else None)
                report["repeatability"][form]=summary
                if len(runs)<MIN_TRIALS:
                    problems.append(form+" insufficient repeats")
                if summary["passed"]!=len(runs):
                    problems.append(form+" incomplete or outside tolerance")
            report["criteria_met"]=not problems
            report["hardware_accepted"]=kind=="measurement" and not problems
        except (ValueError,KeyError,OverflowError,OSError,TypeError,AttributeError) as exc:
            problems.append("invalid campaign: "+str(exc))
            log.writerow(["","","invalid_campaign",str(exc)])
    (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return report


def main():
    p=argparse.ArgumentParser(description="Strict 5 mm lap and return gate, no hardware access")
    p.add_argument("campaign",type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    r=evaluate(a.campaign,a.out)
    print(json.dumps({k:r.get(k) for k in ("source","criteria_met","hardware_accepted","violations",
                                          "repeatability")},ensure_ascii=False,indent=2))
    return 0 if r["hardware_accepted"] else 2


if __name__=="__main__":
    sys.exit(main())

