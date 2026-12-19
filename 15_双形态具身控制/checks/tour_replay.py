"""Closed-loop tour. The same voice request is used as in the browser."""
from pathlib import Path
import argparse
import math
import sys
import time
import json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pilot import Pilot
from pc_brain import Brain
import arena

OUT = Path(__file__).parent / "tour"
OUT.mkdir(exist_ok=True)


def run(engine,form,brain,*,realtime=False,observer=None):
    p=Pilot(engine, form, brain)
    seq=0
    def send(op, **payload):
        nonlocal seq
        seq+=1
        p.command(dict(op=op, stamp=time.monotonic(),epoch=p.epoch,client="tour_test",seq=seq,**payload))

    try:
        t0=time.monotonic()
        if observer is not None:
            p.robot.render(720,450)
            t0=time.monotonic()
        send("voice",text="执行综合任务")
        frames=[]
        stages=[]
        last=None
        nxt=t0+.24
        slow=0
        for i in range(50*205):
            if p.paused:break
            if time.monotonic()>=nxt:
                send("keep")
                nxt=time.monotonic()+.24
            if p.pending and not realtime:
                try:
                    p.pending[2].result(.020)
                except TimeoutError:
                    pass
            p.tick()
            if observer is not None and (i%10==0 or p.paused):
                observer(p)
            if realtime:
                time.sleep(max(0,t0+(i+1)*.02-time.monotonic()))
            phase=p.tour.phase if p.tour else "idle"
            s=p.robot.state()
            if i%5==0 or last!=phase:
                item=[round(s["t"],3),phase,*[round(s[k],5) for k in ("x","y","yaw","vx","pan","tilt")],
                      round(p.v,3),round(p.w,3),p.reason,p.inference_ms]
                frames.append(item)
                if phase!=last:
                    stages.append(item)
                    print(engine,form,item,flush=True)
                    last=phase
        result=dict(form=form,engine=engine,t_sim_s=round(s["t"],2),t_wall_s=round(time.monotonic()-t0,2),
                    distance_home=round(math.hypot(s["x"],s["y"]),4),laps=p.laps,
                    end=p.reason,success=p.laps==1 and "综合任务完成" in p.reason and p.mode=="idle",
                    min_clearance=round(min(arena.clearance(a[2],a[3]) for a in frames),4),
                    coverage=round(p.map_data()["coverage"],4),log=list(p.log),stages=stages)
        filename=engine+"-"+form+("-realtime" if realtime else "-demo" if observer else "")
        (OUT/(filename+".json")).write_text(json.dumps(dict(summary=result,trace=frames), ensure_ascii=False),encoding="utf8")
        print(filename,result["success"], result["t_sim_s"],result["end"],flush=True)
        return result
    finally:
        p.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--engines",nargs="+",default=["quick","physics"])
    parser.add_argument("--forms",nargs="+",default=["walk","roll"])
    parser.add_argument("--realtime",action="store_true")
    args=parser.parse_args()
    brain=Brain()
    runs=[run(e,f,brain,realtime=args.realtime) for e in args.engines for f in args.forms]
    if not all(t["success"] for t in runs):
        raise SystemExit(1)

