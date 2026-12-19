"""Build a reproducible, stdlib-only, simulation-only payload (Python 3.10+)."""
from pathlib import Path
import hashlib, zipfile, json
ROOT=Path(__file__).resolve().parent
FILES='contracts.py demo.py depth_frame.py search.py sim_depth.py sim_field.py desk_session.py console.py test_inbox.py test_depth_frame.py test_mission.py test_session.py'.split()

def build(out):
    out.mkdir(parents=True,exist_ok=True);data={f'tunnel_search/{n}':(ROOT/n).read_bytes() for n in FILES}
    data['device/microduck_app/track_vision.py']=(ROOT.parent/'device/microduck_app/track_vision.py').read_bytes()
    data['README.txt']=b'SIMULATION ONLY. No network, camera, microphone, system service or motor driver. Python 3.10+. Unzip into a new directory. cd tunnel_search; python3 -m unittest -v; python3 demo.py --scenario target --out ./first_run\n'
    data['manifest.json']=json.dumps({k:hashlib.sha256(v).hexdigest() for k,v in sorted(data.items())},indent=2).encode()
    path=out/'microduck-desk-sim.zip'
    with zipfile.ZipFile(path,'w') as archive:
        for k,v in sorted(data.items()):archive.writestr(zipfile.ZipInfo(k),v,compress_type=zipfile.ZIP_DEFLATED)
    (out/'SHA256SUMS').write_text(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+path.name+'\n',encoding='ascii',newline='\n');print(path)
if __name__=='__main__':build(ROOT/'dist')


