"""Read native, placed BReps directly from the FCStd ZIP. No FreeCAD document saves."""
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import FreeCAD
import Part

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CAD = ROOT / '06_MaixCAM/hardware/背部装配-FreeCAD/FT-20261216'
STACK = CAD / 'FT-Stack.FCStd'
TRAIN = ROOT / '07_本地仿真/maixcam_training'
PAIR = {'MainPCB': 'SMainPCB', 'ExtensionPCB': 'PCB', 'FanEnvelope': 'Fan'}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_shape(archive, key):
    shape = Part.Shape()
    shape.importBrepFromString(archive.read(f'{key}.Shape.brp').decode('ascii'))
    if shape.isNull() or len(shape.Solids) != 1 or not shape.isValid():
        raise ValueError(f'Expected one valid placed solid for {key}')
    box = shape.BoundBox
    solid = shape.Solids[0]
    return dict(center_mm=list(box.Center), size_mm=[box.XLength,box.YLength,box.ZLength],
                volume_center_mm=list(solid.CenterOfMass), volume_mm3=solid.Volume)


def extract():
    fit = json.loads((CAD / 'fit.json').read_text('utf8'))
    original = json.loads((TRAIN / 'cad_geometry.json').read_text('utf8'))
    prior = json.loads((TRAIN / 'mass_audit.json').read_text('utf8'))
    keys = list(PAIR.values()) + ['Carrier','Shim']
    keys += [f'Spacer{side}{i}' for side in ('Adapter','Maix') for i in range(4)]
    with ZipFile(STACK) as archive:
        native = {k: native_shape(archive,k) for k in keys}
    pairs = {}
    for k,v in PAIR.items():
        old = {name: original['shapes'][k][name] for name in ('center_mm','size_mm')}
        new = {name: native[v][name] for name in ('center_mm','size_mm')}
        pairs[k] = dict(old=old, new=new, brep=v, baseline_g=prior['rear_assumed_g'][k],
                        delta_mm=[a-b for a,b in zip(new['center_mm'],old['center_mm'])])

    # Independent dimensional checks against the mechanical review's released datums.
    datum = fit['shelf_to_carrier']
    x,y,z = (datum[t] for t in 'XYZ')
    fx,fy = fit['measured_mm']['fan_XY']
    def surface(name, side):
        return native[name]['center_mm'][0] + side*native[name]['size_mm'][0]/2
    checks = [surface('PCB',1)-x, surface('PCB',-1)-(x-1.6),
              surface('Carrier',-1)-(x+datum['interposer_mm']),
              surface('Fan',-1)-surface('Shim',1), surface('Shim',-1)-x,
              native['Fan']['center_mm'][1]-(y-fy), native['Fan']['center_mm'][2]-(z+fx),
              surface('SMainPCB',-1)-(x-1.6-23.96215)]
    holes = fit['measured_mm']['current_PCB_YZ']
    for i in range(4):
        for side, length in [('Maix',22),('Adapter',15)]:
            item = native['Spacer'+side+str(i)]
            checks.append(item['size_mm'][0]-length)
            checks.append(min(max(abs(a-b) for a,b in zip(item['center_mm'][1:],hole)) for hole in holes))
    error = max(map(abs,checks))
    if error > .001:
        raise ValueError(f'World-coordinate cross-check failed by {error:.6f} mm')
    files = (STACK, CAD/'fit.json', TRAIN/'cad_geometry.json', TRAIN/'mass_audit.json')
    results = dict(source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in files},
                   freecad=FreeCAD.Version()[:3], old_frame=prior['frame_origin_cad_mm'],
                   datum_error_mm=error, native=native, pairs=pairs)
    (HERE/'geometry.json').write_text(json.dumps(results, ensure_ascii=False,indent=2),encoding='utf8')
    with (HERE/'geometry.csv').open('w',encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        cols = ['old_center','new_center','delta','old_size','new_size']
        writer.writerow(['old_proxy','new_object','assumed_g']+[c+'_'+axis+'_mm' for c in cols for axis in 'XYZ'])
        for k,row in pairs.items():
            o,n = row['old'],row['new']
            dims = [*o['center_mm'],*n['center_mm'],*row['delta_mm'],*o['size_mm'],*n['size_mm']]
            writer.writerow([k,row['brep'],row['baseline_g'],*[round(x,6) for x in dims]])
    print('Verified',len(native),'native solids. Datum error (mm):',error)


if __name__ == '__main__':
    extract()
