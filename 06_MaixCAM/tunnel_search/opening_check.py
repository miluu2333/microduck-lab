"""Reproduce or audit the simulated side-depth stop / mounted-ID experiment."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from continuous_leg import run
from mount_bench import mounted_tag
from physical_field import POI


def load(p):
    return json.loads(p.read_text())


def window(d, key, time, xy):
    logs = load(d / key / 'adjust.json')
    win = next(e for e in logs if e['event'] == 'window_pass')
    start, end = win['begin'], win['t']
    frames = [e for e in logs if e['event'] == 'verify_sample' and start <= e['t'] <= end]
    folders = sorted((d / key).glob('look*'))
    codes = []
    for e in frames:
        png = folders[-1] / (e['view'] + '.png')
        img = cv2.imdecode(np.fromfile(png, np.uint8), cv2.IMREAD_COLOR)
        codes.append(mounted_tag(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), close_view=True)[0])
    mask = (start - 1e-8 <= time) & (time <= end + 1e-8)
    peak = np.linalg.norm(xy[mask] - POI[key], axis=1).max()
    valid = (len(set(e['view'] for e in frames)) == len(frames) >= 6
             and frames[-1]['t'] - frames[0]['t'] >= 1 - 1e-8
             and all(a['t'] < b['t'] for a,b in zip(frames, frames[1:]))
             and all(code == key for code in codes)
             and all(e['near'] == e['decoded'] == key and e['reason'] == 'accepted'
                     and 0 <= e['range_m'] <= .065 for e in frames) and peak <= .08)
    return dict(ok=bool(valid), n=len(frames), max_cm=round(float(100*peak), 3))


def audit(d, case):
    events = load(d / 'result.json')
    names = [e['event'] for e in events['events']]
    steps = load(d / 'steps.json')
    results = {}
    with np.load(d / 'trajectory.npz') as trajectory:
        xy, t, mode = trajectory['qpos'][:,:2], trajectory['time'], trajectory['mode']
    results['clock'] = bool(events['same_data'] and np.allclose(t, .02*np.arange(1,len(t)+1), rtol=0, atol=1e-8))
    results['landings'] = (len(steps) == events['steps'] > 0
                           and all(s['step'] == i and s['observed'] is None and not s['arrived']
                                   for i,s in enumerate(steps,1))
                           and all(a['foot'] != b['foot'] for a,b in zip(steps,steps[1:])))
    widths = [(s['left'],s['right']) for s in steps]
    first = next((i for i in range(4,len(widths)+1)
                  if all(.9 < x < 4 for pair in widths[i-4:i] for x in pair)), None)
    trigger = 'corridor_blocked' if case == 'blocked' else 'opening_probe'
    i = names.index(trigger)
    start, stop = events['events'][i:i+2]
    tail = mode[start['tick']:]
    peak = 100*np.linalg.norm(xy[start['tick']-1:stop['tick']] - xy[start['tick']-1],axis=1).max()
    results['trigger'] = (first == (None if case=='blocked' else len(steps))
                          and 'junction_trigger' not in names and names.count('opening_probe') == int(case!='blocked'))
    results['brake'] = bool(stop['event']=='stop' and stop['mode']=='baseline' and stop['result']=='held'
                            and peak<=8 and abs(peak-stop['peak_cm'])<.006)
    windows = {'S':window(d,'S',t,xy)}
    if case=='clear':
        windows['J1'] = window(d,'J1',t,xy)
        results['decision'] = events['reason']=='visual_arrival' and events['end_error_cm']<=8
    elif case=='blocked':
        results['decision'] = bool(events['reason']=='corridor_blocked' and 'end_check' not in names
                                   and not (d/'J1').exists() and 'walk' not in tail)
    else:
        views = load(d/'J1/look0/views.json')
        results['decision'] = bool(events['reason']=='adjust_marker_missing' and 'walk' not in tail
                                   and any(v['view'].startswith('up') and v['reason']=='ready' for v in views)
                                   and all(v['sign'] is None for v in views))
    return dict(case=case, passed=all(results.values()) and all(v['ok'] for v in windows.values()),
                checks=results, windows=windows, status=events['reason'], steps=len(steps),
                end_error_cm=events['end_error_cm'], brake_peak_cm=round(float(peak),3))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--audit-only',action='store_true')
    args = p.parse_args()
    rows = []
    for case in ('clear','blocked','hidden'):
        d = args.out / case
        if not args.audit_only:
            run(d,case=='blocked','baseline',opening=True,hide_destination=case=='hidden')
        rows.append(audit(d,case))
    print(json.dumps(rows,indent=2))
    (args.out/'acceptance.json').write_text(json.dumps(rows,indent=2))
    raise SystemExit(0 if all(row['passed'] for row in rows) else 2)
