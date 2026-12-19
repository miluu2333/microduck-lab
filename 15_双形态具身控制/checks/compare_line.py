"""Run pixel-only line following for all available forms and dynamics."""
from pathlib import Path
import sys, json, math, time, argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from plant import make_plant
import arena
from senses import line
import numpy as np


def run(engine, form, duration, save=False, fixed=False):
    robot = make_plant(engine,form)
    result = []
    try:
        loss = 0
        msg = "到时"
        heading = 0.
        last_yaw = 0.
        for i in range(int(duration * 50)):
            s = robot.state()
            if i % 5 == 0:
                pan, tilt = (0., -.24) if fixed else (s["pan"], s["tilt"])
                img = arena.camera(s["x"],s["y"],s["yaw"],pan,tilt)
                cmd = line(img,pan,tilt,form)
                loss = 0 if cmd["ok"] else loss + 1
                if save and (i%250==0 or loss==1):
                    Path(f"checks/{engine}_{form}_{i}.jpg").write_bytes(arena.jpg(img))
                if loss > 5: msg="丢线";break
                error = float(arena.track_error(s["x"],s["y"]))
                result.append([i/50,s["x"],s["y"],s["yaw"],s["vx"],pan,tilt,cmd["vx"],cmd["wz"],error])
                if abs(error)>.36: msg="偏离";break
                if heading > 5.8 and s["x"]>=0. and s["y"] < .25:
                    msg="一圈";break
            s = robot.step(cmd["vx"],0,cmd["wz"],0,-.24)
            if s["fallen"]: msg="跌倒";break
            dy = s["yaw"]-last_yaw
            heading += math.atan2(math.sin(dy),math.cos(dy))
            last_yaw = s["yaw"]
        a=np.asarray(result)
        if len(a):
            np.savetxt(f"checks/{engine}_{form}.csv", a, delimiter=",",fmt="%.5f",
                       comments="",header="t,x,y,yaw,vx,pan,tilt,v_ref,w_ref,error_m")
        return dict(engine=engine,form=form,reason=msg,time=i/50,heading=round(heading,3),
                    max_error=round(float(abs(a[:,-1]).max()),4) if len(a) else None,
                    rms=round(float(np.sqrt((a[:,-1]**2).mean())),4) if len(a) else None)
    finally:
        robot.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--duration",type=float,default=60)
    p.add_argument("--fixed",action="store_true")
    p.add_argument("--save",action="store_true")
    p.add_argument("--engines",nargs="+",default=["quick","physics"])
    args=p.parse_args()
    records=[]
    for engine in args.engines:
        for form in ("walk","roll"):
            r=run(engine,form,args.duration,args.save,args.fixed)
            records.append(r)
            print(r,flush=True)
    Path("checks/line.json").write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding="utf8")

