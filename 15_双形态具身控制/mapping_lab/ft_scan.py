"""Compare initial ToF survey without changing obstacles or mapping thresholds."""
import sys, math, shutil
from pathlib import Path
out=Path(__file__).resolve().parent/"experiments"
sys.path.insert(0,str(out.parents[1]))
from pilot import Pilot
from checks.check_control import run

def trials(settings):
    ref=Pilot._nav
    try:
        for rate,amp in settings:
            def turn(p,s):
                ref(p,s)
                if not p.paused and p.reason in ("原地扫描","前沿扫描"):
                    p.pan=amp*math.sin(2*p.mapper._scan)
                    p.w=rate
                else:
                    p.pan=0.
            Pilot._nav=turn
            print("setting",rate,amp,flush=True)
            result=run("ft","walk","explore",out)
            shutil.copyfile(out/"ft-walk-explore.json",out/f"ft-walk-wave-{rate}-{amp}.json")
            if result['reason']=='可达前沿已探索' and result['coverage']>.52 and result['min_clearance_m']>.23:break
    finally:
        Pilot._nav=ref
if __name__=="__main__":
    trials([(.55,.10),(.55,-.10),(.55,.05),(.50,.10),(.50,0),(.45,.08),(.55,.14),(.48,0),(.52,.08),(.52,0),(.5,-.10),(.54,.06)])
