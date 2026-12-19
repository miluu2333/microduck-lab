"""Volume/mass audit for printed parts (binary STL, no external deps)."""
import json
import struct
import sys
from pathlib import Path

import numpy as np

DENSITY = {'pla': 1.24, 'petg': 1.27}


def load_binary_stl(path):
    raw = Path(path).read_bytes()
    if raw[:5] == b'solid' and b'facet' in raw[:200]:
        raise SystemExit(f'ASCII STL not supported: {path}')
    n = struct.unpack('<I', raw[80:84])[0]
    rec = np.frombuffer(raw[84:84 + n * 50], dtype=np.uint8).reshape(n, 50)
    tri = rec[:, 12:48].copy().view('<f4').reshape(n, 3, 3).astype(np.float64)
    return tri


def volume(tri):
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    return float(np.abs(np.einsum('ij,ij->i', a, np.cross(b, c)).sum()) / 6.0)


def audit(paths, density):
    rows = []
    for p in paths:
        tri = load_binary_stl(p)
        v = volume(tri)
        lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
        rows.append(dict(file=Path(p).name, triangles=int(len(tri)),
                         volume_cm3=round(v / 1000.0, 3),
                         mass_g=round(v / 1000.0 * density, 2),
                         bbox_mm=[round(float(x), 1) for x in (hi - lo)]))
    return rows


if __name__ == '__main__':
    density = DENSITY[sys.argv[1]] if len(sys.argv) > 1 else DENSITY['pla']
    rows = audit(sys.argv[2:], density)
    print(json.dumps(rows, ensure_ascii=False, indent=1))
