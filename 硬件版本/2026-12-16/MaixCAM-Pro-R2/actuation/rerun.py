"""Re-run saved experimental conditions in series. Pass zero or more filename stems."""
from bench_act import HERE, config, json, single, sys


def main():
    cases={f.stem:f for f in sorted((HERE/'results').glob('*.json'))}
    for k in sys.argv[1:] or cases:
        spec=json.loads(cases[k].read_text(encoding='utf8'))
        expected=config(spec['scenario'])
        assert json.loads(json.dumps(expected))==spec['conditions']
        run=single(spec['form'],spec['hz'],spec['encoding'],spec['scenario'],
                   spec['profile'],spec['delay'],spec['options'])
        for fld in ('key','reason','max_mm','stop_peak_mm','stop_mm','exceed_samples','lap_samples','packets'):
            if spec[fld]!=run[fld]:
                raise RuntimeError(f'{k} changed {fld} from {spec[fld]} to {run[fld]}')


if __name__=='__main__':main()
