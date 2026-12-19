"""Build and smoke-test a dependency-free desktop simulation bundle."""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
FILES=(
    'console.py','contracts.py','demo.py','depth_frame.py','desk_session.py','scenarios_check.py',
    'search.py','sim_depth.py','sim_field.py','test_depth_frame.py','test_inbox.py','test_mission.py',
    'test_session.py',
)
README="""MicroDuck desktop simulation only. No robot drivers, models or third-party dependencies.
Python 3.10+. Unzip into a new directory, then run from tunnel_search:
  python -m unittest -q
  python scenarios_check.py --out ./first_run
  python console.py
Use the text commands printed by the console. ASR/WAV and MuJoCo are source-tree-only options.
Do not install this zip as a MaixCAM app.
"""


def build(out):
    out.mkdir(parents=True,exist_ok=False)
    entries={f'tunnel_search/{name}':(HERE/name).read_bytes() for name in FILES}
    entries['device/microduck_app/track_vision.py']=(HERE.parent/'device/microduck_app/track_vision.py').read_bytes()
    entries['README.txt']=README.encode('utf-8')
    entries['manifest.json']=(json.dumps({
        name:hashlib.sha256(data).hexdigest() for name,data in sorted(entries.items())
    },indent=2)+'\n').encode()
    archive=out/'microduck-desk-sim.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,data in sorted(entries.items()):
            info=zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0))
            z.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED)
    (out/'SHA256SUMS').write_text(f'{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n',encoding='ascii',newline='\n')
    return archive


def check(archive):
    expected=f'{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n'.encode('ascii')
    if (archive.parent/'SHA256SUMS').read_bytes()!=expected:
        raise RuntimeError('invalid SHA256SUMS')
    with tempfile.TemporaryDirectory(prefix='microduck_desk_') as scratch:
        with zipfile.ZipFile(archive) as z:
            manifest=json.loads(z.read('manifest.json'))
            if set(z.namelist())!=set(manifest)|{'manifest.json'}:
                raise RuntimeError('archive/manifest mismatch')
            for name,digest in manifest.items():
                if hashlib.sha256(z.read(name)).hexdigest()!=digest:
                    raise RuntimeError(f'hash mismatch: {name}')
            z.extractall(scratch)
        folder=Path(scratch)/'tunnel_search'
        def run(*args,stdin=None):
            return subprocess.run([sys.executable,'-I','-X','utf8',*args],cwd=folder,
                                  input=stdin,capture_output=True,encoding='utf-8',check=True)
        unit=run('-m','unittest','discover','-q')
        # -I drops the working directory for script imports; explicitly add just the
        # extracted folder, never the source tree or PYTHONPATH.
        def script(path,*args,stdin=None):
            return run('-c','import os,runpy,sys;sys.path.insert(0,os.getcwd());sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")',
                       path,*args,stdin=stdin)
        scenarios=script('scenarios_check.py','--out','matrix')
        console=script('console.py','--out','console_output',stdin='查询状态\n无效命令\n:quit\n')
        states=[json.loads(line)['status'] for line in console.stdout.splitlines() if line.startswith('{')]
        if states!=['idle','rejected'] or 'Ran 0 tests' in unit.stderr:
            raise RuntimeError('unexpected smoke results')
        return dict(unit=unit.stderr.strip(),scenarios=scenarios.stdout.strip(),
                    console=states,matrix=json.loads((folder/'matrix/index.json').read_text()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path)
    path=build(p.parse_args().out)
    result=check(path.resolve())
    (path.parent/'smoke.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['unit'],result['scenarios'],result['console'],sep='\n')
