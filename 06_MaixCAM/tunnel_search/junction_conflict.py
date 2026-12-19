"""Replace a rendered station sign after correct lock; fixture only, no pose reset."""
import argparse,json,math
from pathlib import Path
import mujoco as mj,numpy as np
from mounted_approach import trial
from physical_field import POI
from sensor_scene import IDS

def swap(i,cam,b):
    if i!=4:return False
    ids={v:k for k,v in IDS.items()};delta=np.array(POI['J1'])-POI['A']
    for g in range(b.m.ngeom):
        name=b.m.geom(g).name or ''
        if name=='plateJ1' or name.startswith(f"tag{ids['J1']}_"):b.m.geom_group[g]=5
        elif name=='plateA' or name.startswith(f"tag{ids['A']}_"):b.m.geom_pos[g,:2]+=delta
    mj.mj_forward(b.m,b.d);return True

def check(d):
    r=trial(d,'clear',.97,0.,expected_id='J1',brake_mode='zero20',walking_fixture=swap);events={v['event']:v for v in r['events']};codes=[(v['tick'],v['obs']['code']) for v in r['frames'] if v['obs']];q=np.load(d/'trajectory.npz');settle=events.get('settled');brake=events.get('brake_unexpected_marker');changed=events.get('fixture_changed');foreign=[t for t,k in codes if k=='A'];held=json.loads((d/'brake.json').read_text())['result'] if (d/'brake.json').exists() else None
    ok=bool(changed and brake and foreign and settle and held=='held' and r['reason']=='unexpected_marker' and any(t<=changed['tick'] and k=='J1' for t,k in codes) and changed['tick']<foreign[0]==brake['tick'] and not np.any(q['mode'][settle['tick']:]=='walk'));report=dict(passed=ok,reason=r['reason'],codes=codes,hold=held,brake_tick=brake['tick'] if brake else None,swap_tick=changed['tick'] if changed else None);(d/'decision.json').write_text(json.dumps(report,indent=2));print(report);return ok
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);raise SystemExit(0 if check(p.parse_args().out) else 2)
