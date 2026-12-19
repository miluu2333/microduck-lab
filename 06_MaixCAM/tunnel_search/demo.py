import argparse

import csv

import json

from pathlib import Path

from xml.sax.saxutils import escape

from contracts import parse_command

from search import Search

from sim_field import SCENARIOS, SimField





def export(out, result, evidence):

    out.mkdir(parents=True, exist_ok=True)

    if any((out / name).exists() for name in ('mission.json', 'route.csv', 'route.svg', 'evidence.ppm')):

        raise ValueError(f'output already contains a run: {out}; choose a new --out')

    (out / 'mission.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')

    xy = result['route']

    with (out / 'route.csv').open('w', newline='', encoding='utf8') as f:

        w = csv.writer(f)

        w.writerow(('sim_step', 'x_m', 'y_m'))

        w.writerows((i, *p) for i, p in enumerate(xy))

    xs, ys = zip(*xy)

    scale = min(420/max(.1, max(xs)-min(xs)), 240/max(.1, max(ys)-min(ys)))

    pts = [(35+(x-min(xs))*scale, 35+(max(ys)-y)*scale) for x,y in xy]

    path = ' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)

    name = escape(f"SIMULATION | {result['status']} | {result['reason']} | {result['steps']} steps")

    markers = ''.join(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{color}"/>' for (x,y),color in zip((pts[0],pts[-1]),('#1b873f','#d84532')))

    (out / 'route.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 320"><rect width="500" height="320" fill="white"/><text x="20" y="20" font-size="13">{name}</text><polyline points="{path}" fill="none" stroke="#395cad" stroke-width="3"/>{markers}<text x="20" y="305" font-size="12">Green: start; red: end; no forced closure</text></svg>', encoding='utf8')

    if evidence:

        (out / 'evidence.ppm').write_bytes(f'P6\n{evidence.w} {evidence.h}\n255\n'.encode() + evidence.rgb)





def run(scenario, command, out=None):

    field = SimField(scenario)

    task = parse_command(command)

    if task == 'status':
        result = dict(status='idle', reason='no_active_mission', steps=0, checked=[], unresolved=[],
                      topology={}, events=[], route=[(0.,0.)], source='simulation', route_basis='no movement',
                      scenario=scenario, command=command, stop_calls=0)
        if out is not None:
            export(out, result, None)
        return result
    if task not in ('red_marker', 'stop'):
        raise ValueError('unhandled task')
    solver = Search(field, cancelled=lambda: task == 'stop' or (scenario == 'cancel' and field.steps >= 5))

    result = solver.run()

    result.update(source='simulation', route_basis='simulated displacement; not leg odometry', scenario=scenario, command=command, stop_calls=field.stops)

    if out is not None:

        export(out, result, solver.evidence)

    return result





if __name__ == '__main__':

    p = argparse.ArgumentParser(description='Offline dark tunnel mission (no motors)')

    p.add_argument('--scenario', choices=SCENARIOS, default='target')

    p.add_argument('--command', default='探索并寻找红色标志')

    p.add_argument('--out', type=Path, default=None)

    a = p.parse_args()

    try:

        from datetime import datetime

        out = a.out or Path('output') / (a.scenario+'-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))

        result = run(a.scenario, a.command, out)

    except ValueError as exc:

        p.error(str(exc))

    print(json.dumps({k:result[k] for k in ('source','scenario','status','reason','steps','checked','unresolved')}, ensure_ascii=False, indent=2))

