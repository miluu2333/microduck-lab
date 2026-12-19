"""Mounted perception promotion gate; every requested view is required. No partial pass."""
import argparse,json
from pathlib import Path
from mount_dynamic import trial

def run(out):
    out.mkdir(parents=True,exist_ok=False);cases=[]
    for key,station,target,dark in [('start','S','B',False),('target','B','B',False),('absent','B',None,False),('dark','S','B',True)]:
        folder=out/key;folder.mkdir();rows=trial(folder,station,target,dark);(folder/'views.json').write_text(json.dumps(rows,indent=2));m={r['view']:r for r in rows if r['reason']=='ready'}
        gates=dict(ahead=('ahead' in m and m['ahead']['red']==(key=='target')),marker=('up' in m and m['up']['near_sign']==(None if dark else station)),floor=('down' in m and m['down']['clearance']==('clear' if station=='S' else 'blocked')),side_views=all(v in m for v in ['left','center','right','return']))
        cases.append(dict(case=key,gates=gates,final_view=rows[-1]['view'],stop=rows[-1]['reason'],passed=all(gates.values())));print(cases[-1],flush=True)
    report=dict(cases=cases,promote_to_navigation=all(c['passed'] for c in cases),hardware_approved=False);(out/'decision.json').write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);report=run(p.parse_args().out);raise SystemExit(0 if report['promote_to_navigation'] else 2)
