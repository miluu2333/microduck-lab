"""Static inspection only: never imports the app, executes binaries, or contacts a board."""
import argparse
import hashlib
import json
import re
import struct
import zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
DEFAULT_APP=HERE.parent/'device/microduck_app'


def manifest(text):
    head,_,tail=text.partition('\nfiles:\n')
    version=re.search(r'^version:\s*([0-9.]+)\s*$',head,re.M)
    if not version or not tail:
        raise ValueError('unsupported app manifest')
    files=[]
    for line in tail.splitlines():
        if not line.strip():continue
        m=re.fullmatch(r'  - ([a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*)',line)
        if not m or {'.','..'}.intersection(m[1].split('/')):
            raise ValueError(f'unsupported manifest entry: {line}')
        files.append(m[1])
    if not files or len(files)!=len(set(files)):
        raise ValueError('empty or duplicate manifest files')
    return version[1],set(files)


def inspect(app,archive):
    version,paths=manifest((app/'app.yaml').read_text(encoding='utf-8'))
    prefix='microduck/'
    names={prefix+name for name in paths}
    with zipfile.ZipFile(archive) as z:
        listed=z.namelist()
        missing=sorted(names-set(listed))
        extra=sorted(set(listed)-names)
        wrong_crc=z.testzip()
        duplicate=len(set(listed))!=len(listed)
        drift=[];syntax_errors=[];missing_source=[]
        for path in sorted(paths):
            file=app/path
            if not file.is_file():
                missing_source.append(path);continue
            if prefix+path not in listed:continue
            data=z.read(prefix+path)
            if data!=file.read_bytes():drift.append(path)
            if path.endswith('.py'):
                try:compile(data,path,'exec')
                except SyntaxError as exc:syntax_errors.append(f'{path}:{exc.lineno}: {exc.msg}')
        binary=z.read(prefix+'libvelstand.so') if prefix+'libvelstand.so' in listed else b''
    elf=None
    if len(binary)>=20 and binary[:4]==b'\x7fELF' and binary[4] in (1,2) and binary[5] in (1,2):
        order='<' if binary[5]==1 else '>'
        kind,machine=struct.unpack_from(order+'HH',binary,16)
        elf=dict(bits=32 if binary[4]==1 else 64,endian='little' if order=='<' else 'big',
                 type=kind,machine=machine)
    return dict(version=version,archive=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                manifest_count=len(paths),zip_count=len(listed),missing=missing,extra=extra,duplicate=duplicate,
                wrong_crc=wrong_crc,missing_source=missing_source,source_drift=drift,syntax_errors=syntax_errors,
                native_header=elf,static_match=not any((missing,extra,duplicate,wrong_crc,missing_source,drift,syntax_errors,not elf)),
                board_runtime_verified=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--app',type=Path,default=DEFAULT_APP)
    p.add_argument('--archive',type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    version,_=manifest((a.app/'app.yaml').read_text(encoding='utf-8'))
    report=inspect(a.app,a.archive or a.app/f'dist/microduck_v{version}.zip')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(report,indent=2)+'\n'
    a.out.write_text(text,encoding='utf-8')
    print(text)
    raise SystemExit(0 if report['static_match'] else 2)
