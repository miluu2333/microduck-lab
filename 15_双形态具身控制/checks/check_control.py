"""Accelerated task-level end-to-end run. Only heartbeats, no ground truth steering."""
from pathlib import Path
import sys, json, time, math, argparse
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot import Pilot
import arena


def run(engine, form, task, out):
    p = Pilot(engine=engine,form=form)
    now = time.monotonic()
    client = "testpilot"
    try:
        p.command(dict(op="start",mode=task,client=client,stamp=now,epoch=p.epoch,seq=1,x=.87,y=0.),now)
        seq = 1
        trace = []
        errors = []
        timings = []
        mindist = 3.
        seen = set()
        t0 = time.monotonic()
        for i in range(50*dict(line=86,look=6,mission=65,explore=200,goal=30)[task]):
            if i % 17 == 0:
                seq += 1
                p.command(dict(op="keep",client=client,stamp=now,epoch=p.epoch,seq=seq),now)
            at = time.perf_counter()
            p.tick(now)
            timings.append(time.perf_counter()-at)
            now += .02
            if i%10 == 0 or p.paused:
                s=p.robot.state()
                seen.add(p.reason)
                err=float(arena.track_error(s["x"],s["y"]))
                errors.append(err)
                mindist=min(mindist, arena.clearance(s["x"],s["y"]))
                trace.append([round(i/50,3),*[round(s[k],4) for k in ("x","y","yaw","pan","tilt","vx")],round(p.v,4),round(p.w,4),p.reason])
            if p.paused or p.laps >= 1:break
        state=p.snapshot(now)
        m=p.map_data()
        s=state["pose"]
        record=dict(form=form, engine=engine, task=task, steps=i+1, seconds=(i+1)/50, reason=state["reason"],
                    paused=state["paused"],end=[round(s[k],4) for k in ("x","y","yaw")], laps=p.laps,
                    min_clearance_m=round(mindist,4), coverage=round(m["coverage"],4),
                    max_track_error_m=round(max(map(abs, errors)),4) if task=="line" else None,
                    pan=round(s["pan"],4),tilt=round(s["tilt"],4),marker=p.overlay.get("marker"),
                    seen=sorted(seen),cpu_wall_s=round(time.monotonic()-t0,2))
        (out/f"{engine}-{form}-{task}.json").write_text(json.dumps(dict(summary=record,trace=trace),ensure_ascii=False),encoding="utf8")
        print(json.dumps(record,ensure_ascii=False),flush=True)
        return record
    finally:
        p.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tasks",nargs="*",default=["line","look","goal","mission","explore"])
    parser.add_argument("--engines",nargs="+",default=["quick","physics"])
    parser.add_argument("--forms",nargs="+",default=["walk","roll"])
    args=parser.parse_args()
    out=Path(__file__).parent/"tasks"
    out.mkdir(exist_ok=True)
    for task in args.tasks:
        for engine in args.engines:
            for form in args.forms:
                run(engine, form, task, out)

