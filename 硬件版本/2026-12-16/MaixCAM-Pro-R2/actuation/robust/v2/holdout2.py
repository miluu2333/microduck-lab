"""Pre-declared v2 test set. All failed v1 validation cases are development now."""
from pathlib import Path
import hashlib
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from protocol import HELD as FIRST, MODES
V2={
    'nnw':(193157,(-.65,+.50),-.10),
    'nne':(456791,(+.65,+.50),+.10),
    'ssw':(735913,(-.65,-.50),+.10),
    'sse':(949687,(+.65,-.50),-.10),
}
assert not set(s[0] for s in V2.values())&set(s[0] for s in FIRST.values())
VALIDATION2=tuple((form,name,mode) for form in ('walk','roll') for name in V2 for mode in MODES)


def conditions(case):
    seed,bias,heading=V2[case]
    return dict(seed=seed,bias_mm=bias,yaw_bias_deg=heading,noise_mm=2.,
                yaw_noise_deg=.5,speed_noise_mm_s=3.,delay_steps=2)
