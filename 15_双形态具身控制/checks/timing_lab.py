"""Vary the earliest delivery step of real ONNX inferences, keep all expiry checks."""
from pathlib import Path
import json,hashlib,sys,math,time,argparse
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from pilot import Pilot
from pc_brain import Brain

class DelayedPilot(Pilot):
    def _submit_brain(self,s,now):
        if self.pending is None:
            self.submitted_step=self.steps
        super()._submit_brain(s,now)

    def _poll_brain(self,now):
        if self.pending:
            elapsed=self.steps-self.submitted_step
            if elapsed<self.delivery_steps:
                return
            if self.pending[2].done():self.deliveries.append(elapsed)
        super()._poll_brain(now)

def run(engine,form,steps,brain):
    p=DelayedPilot(engine,form,brain)
    p.delivery_steps=steps
    p.deliveries=[]
    trace=[]
    try:
        seq=0
        def send(op,**kw):
            nonlocal seq
            seq+=1
            p.command(dict(op=op,stamp=time.monotonic(),epoch=p.epoch,client="timing_review",seq=seq,**kw))
        send("voice",text="执行综合任务")
        next_keep=time.monotonic()+.24
        last=None
        for t in range(11000):
            if p.paused:break
            if time.monotonic()>=next_keep:
                send("keep")
                next_keep=time.monotonic()+.24
            if p.pending and p.steps-p.submitted_step>=steps:
                try:p.pending[2].result(.03)
                except TimeoutError:pass
            p.tick()
            phase=p.tour.phase if p.tour else "idle"
            if t%5==0 or last!=phase:
                s=p.robot.state()
                trace.append([phase]+[round(x,5) for x in (s["t"],s["x"],s["y"],s["yaw"],s["vx"],s["height"],p.v,p.w)]+[p.reason])
            last=phase
        end=p.robot.state()
        delta=0.
        s=end
        if not end["fallen"]:
            for _ in range(100):
                s=p.robot.step(0.,0.,0.)
                delta=max(delta,math.hypot(s["x"]-end["x"],s["y"]-end["y"]))
                if s["fallen"]:break
        error=math.hypot(s["x"],s["y"])
        success=("综合任务完成" in p.reason and not s["fallen"] and p.laps==1 and error<=.16 and delta<.035)
        summary=dict(engine=engine,form=form,success=success,minimum_steps=steps,
                     returned_steps=p.deliveries,seconds=round(end["t"],2),reason=p.reason,
                     post_2s_error=round(error,5),post_max_drift=round(delta,5),fallen=bool(s["fallen"]))
        print({k:v for k,v in summary.items() if k!="returned_steps"},flush=True)
        return dict(summary=summary,trace=trace)
    finally:p.close()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--delta",nargs="+",type=int,default=[1,3,5])
    ap.add_argument("--engines",nargs="+",default=["ft"])
    ap.add_argument("--forms",nargs="+",default=["walk","roll"])
    ap.add_argument("--tag",default="timing")
    args=ap.parse_args()
    brain=Brain()
    brain.warmup()
    runs=[]
    source={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ("pilot.py","locomotion.py","itinerary.py","pc_brain.py","mapping.py")}
    for engine in args.engines:
        for form in args.forms:
            for dt in args.delta:
                runs.append(run(engine,form,dt,brain))
                (HERE/(args.tag+".json")).write_text(json.dumps(dict(source=source,runs=runs),ensure_ascii=False),encoding="utf8")
    if not all(r["summary"]["success"] for r in runs):raise SystemExit(1)

if __name__=="__main__":main()
