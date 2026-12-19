"""Isolate the last controller transition across a range of gait phases/approach angles."""
import json,math,sys,time,hashlib,argparse,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from pilot import Pilot
from itinerary import Tour

def original():
    path=HERE/"history/ft-arrival/itinerary.py"
    spec=importlib.util.spec_from_file_location("earlier_tour",path)
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old.Tour.regulate_return=lambda *args:None
    return old.Tour

def sample(p,goal,factory):
    p.reset(p.engine,p.form)
    now=time.monotonic()
    def send(seq,op,**kwargs):
        p.command(dict(client="landing_0",seq=seq,op=op,epoch=p.epoch,stamp=now,**kwargs),now)
    send(1,"start",mode="goal",x=goal[0],y=goal[1])
    p.tour=factory(tuple(goal),phase="return")
    settle=None
    trail=[]
    for i in range(900):
        if i%13==0:send(i+2,"keep")
        p.tick(now);now+=.02
        s=p.robot.state()
        if settle is None and p.tour and p.tour.phase=="settle":
            settle=round(abs(s["vx"]),5)
        if i%5==0 or p.paused:
            trail.append([round(x,5) for x in (s["t"],s["x"],s["y"],s["yaw"],s["height"],s["vx"],p.v,p.w)])
        if p.paused:break
    end=s
    drift=0.
    if not end["fallen"]:
        for _ in range(100):
            s=p.robot.step(0.,0.,0.)
            drift=max(drift,math.hypot(s["x"]-end["x"],s["y"]-end["y"]))
            if s["fallen"]:break
    error=math.hypot(s["x"]-goal[0],s["y"]-goal[1])
    ok=("综合任务完成" in p.reason and not s["fallen"] and error<=.16 and drift<=.035 and abs(s["vx"])<.045)
    return dict(goal=goal,success=ok,fallen=bool(s["fallen"]),reason=p.reason,settle_v=settle,
        seconds=round(end["t"],3),end_v=round(abs(end["vx"]),6),after_2s_speed=round(abs(s["vx"]),6),
        after_2s_error=round(error,5),max_drift=round(drift,5),trace=trail)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--engines",nargs="+",default=["ft","physics"])
    ap.add_argument("--versions",nargs="+",default=["prior","current"])
    ap.add_argument("--label",default="arrival")
    args=ap.parse_args()
    goals=[(.66,.0),(.71,0.),(.78,0.),(.87,0.),(.94,0.),(1.02,0.),(.85,.09),(.85,-.09),
           (.90,.16),(.90,-.16),(.82,.23),(.82,-.23)]
    for e in args.engines:
        p=Pilot(e,"walk")
        try:
            for label in args.versions:
                fac=original() if label=="prior" else Tour
                results=[sample(p,g,fac) for g in goals]
                paths=["pilot.py","itinerary.py","locomotion.py","mapping.py"]
                version={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in paths}
                summary=dict(engine=e,version=label,passed=sum(r["success"] for r in results),
                             fallen=sum(r["fallen"] for r in results),
                             max_drift=max(r["max_drift"] for r in results),
                             mean_settle_speed=round(sum((r["settle_v"] or 0.) for r in results)/max(1,sum(r["settle_v"] is not None for r in results)),5),
                             failed=[(r["goal"],r["reason"]) for r in results if not r["success"]])
                print(summary,flush=True)
                (HERE/(args.label+"-"+e+"-"+label+".json")).write_text(
                    json.dumps(dict(summary=summary,current_code=version,runs=results),ensure_ascii=False),encoding="utf8")
        finally:
            p.close()

if __name__=="__main__":
    main()
