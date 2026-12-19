"""CPU-only detail extraction for R3-EVAL-03 (model_298): stand failures,
straight range, angle per-cell criterion counts, wz saturation field differences,
and per-cell comparison with model_99.  Prints only; no files written."""
import json
import numpy as np

full = json.load(open('reports/eval/cascade_speed_model298_full.json', encoding='utf-8'))
ang = json.load(open('reports/eval/cascade_speed_model298_angle.json', encoding='utf-8'))
m99 = json.load(open('reports/eval/cascade_model99_angle.json', encoding='utf-8'))

st = [c for c in full['cells'] if c['cell'] == 'stand'][0]
dr = st['values']['drift_cm']
yw = st['values']['yaw_drift_deg']
print('stand drift_cm:', [round(v, 3) for v in dr])
print('stand n_drift_ge_5cm:', sum(v >= 5.0 for v in dr),
      'n_yaw_ge_12:', sum(v >= 12.0 for v in yw))
sr = [c for c in full['cells'] if c['cell'] == 'straight5m'][0]
print('straight forward range:', round(min(sr['values']['forward_m']), 4),
      round(max(sr['values']['forward_m']), 4))

print('\nANGLE cell criteria counts (from cells[].values):')
for c in ang['cells']:
    v = c['values']
    name = c['cell']
    fam = c['family']
    moved = np.array(v.get('travel_m', []))
    entry = np.array(v.get('entry_s', []))
    over = np.array(v.get('overshoot_deg', []))
    rms = np.array(v.get('rms_deg', []))
    n_moved = int((moved > 0.10).sum()) if moved.size else None
    if fam == 'heading':
        n_entry = int((entry <= 1.0).sum())
        n_over = int((over <= 5.0).sum())
        extra = f'entry_ok={n_entry} over_ok={n_over}'
    else:
        n_rms = int((rms <= 12.0).sum())
        extra = f'rms_ok={n_rms}'
    tp50 = round(float(np.median(moved)), 4) if moved.size else None
    print(f'  {name:<12} moved_ok={n_moved} {extra} falls={c["falls"]} '
          f'travel_p50={tp50} pass_rate={c["pass_rate"]:.2f}')


def wzdiff(rep):
    out = []
    for c in rep['cells']:
        s = c['summary']

        def f(k):
            return (s.get(k) or {}).get('mean')
        a, b, d = f('wz_sat_frac'), f('wz_unsat_over_wmax_frac'), f('wz_cmd_at_limit_frac')
        if not (a == b == d):
            out.append((c['cell'], a, b, d))
    return out


print('\nwz three-field differences: full=', wzdiff(full), ' angle=', wzdiff(ang))

g = ang['groups']['angle']
print('\nangle group mean/p50/p95:')
for k in ('heading_err_deg', 'yaw_rate_err', 'yaw_rate_err_step_p95',
          'wz_cmd_at_limit_frac', 'entry_s', 'overshoot_deg', 'rms_deg',
          'travel_m', 'mae_final_deg', 'lateral_drift_final'):
    print(' ', k, 'mean', round(g['metrics'][k], 4),
          'p50', round(g['metrics_p50'][k], 4), 'p95', round(g['metrics_p95'][k], 4))

m99p = {c['cell']: c['pass_rate'] for c in m99['cells']}
m99falls = {c['cell']: c['falls'] for c in m99['cells']}
print('\nper-cell pass: model_298 vs model_99:')
for c in ang['cells']:
    print(f'  {c["cell"]:<12} 298={c["pass_rate"]:.2f} 99={m99p[c["cell"]]:.2f} '
          f'falls298={c["falls"]} falls99={m99falls[c["cell"]]} not_verified={c["not_verified"]}')
