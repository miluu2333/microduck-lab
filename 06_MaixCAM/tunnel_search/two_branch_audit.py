"""Re-decode station and target evidence, without issuing any motion commands."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from endpoint_target import frame_result, verdict
from physical_field import POI
from return_j1_audit import arrival_window


def audit(folder,fixture):
    root=folder/'branch'
    result=json.loads((folder/'result.json').read_text())
    if not (root/'events.json').exists():
        return dict(passed=False,reason=result['reason'],actions=[],targets={},arrivals={})
    events=json.loads((root/'events.json').read_text())
    centers=json.loads((folder/'fixture.json').read_text())['centers'] if (folder/'fixture.json').exists() else POI
    with np.load(folder/'trajectory.npz') as tr:
        q,mode=tr['qpos'],tr['mode']
    targets={}
    arrivals={}
    for sub,code in [('B','B'),('junction0/J1','J1'),('cross/A','A'),
                     ('junction1/J1','J1'),('home/S','S')]:
        arrivals[sub]=arrival_window(root/sub,q,mode,code,centers[code])['confirmed']
        path=root/sub/'target'
        if not (path/'target.json').exists():continue
        rec=json.loads((path/'target.json').read_text())
        views={e['view']:e for e in json.loads((path/'views.json').read_text())}
        samples=rec['samples'];frames=[]
        for sample in samples:
            name=sample['view']
            im=cv2.imdecode(np.fromfile(path/(name+'.png'),np.uint8),cv2.IMREAD_COLOR)
            frames.append(frame_result(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)) if views[name]['reason']=='ready' else 'unusable')
        ticks=[e['tick'] for e in samples]
        targets[code]=dict(frames=frames,status=verdict(frames),verified=bool(
            [e['view'] for e in samples]==['target1','target2'] and ticks[0]<ticks[1] and
            all(mode[t-1]=='pose' for t in range(ticks[0],ticks[1]+1)) and
            rec['result']==verdict(frames) and frames==[e['result'] for e in samples]))
    both=fixture!='B'
    expected='not_seen_at_either' if fixture=='absent' else 'found_'+fixture
    expected_actions=(['inspect_A'] if both else [])+[expected]
    actions=[e['action'] for e in events if e['event']=='decision']
    passed=(result.get('same_data') is True and mode[-1]=='pose' and
            result['reason']==expected+'_home_confirmed' and actions==expected_actions and
            all(arrivals[k] for k in (['cross/A','junction1/J1'] if both else [])+['B','junction0/J1','home/S']) and
            set(targets)==({'A','B'} if both else {'B'}) and all(
                t['verified'] and t['status']==('target_found' if c==fixture else 'target_not_seen_here')
                for c,t in targets.items()))
    return dict(passed=bool(passed),reason=result['reason'],actions=actions,targets=targets,arrivals=arrivals)


if __name__=='__main__':
    base=Path(sys.argv[1])
    rows={c:audit(base/c,c) for c in ('B','A','absent')}
    (base/'search_audit.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows,indent=2))
    sys.exit(0 if all(r['passed'] for r in rows.values()) else 2)
