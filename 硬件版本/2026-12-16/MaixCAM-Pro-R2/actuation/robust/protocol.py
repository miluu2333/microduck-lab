"""Preregistered simulation conditions. All distances in scenario tuples are mm."""
from hashlib import sha256
from pathlib import Path
import json

# Development can use any existing scenario from the sibling line_precision run.
# The four new sensor seeds below are reserved for a one-time frozen validation.
HELD={
    'nw':(612341,(-.65,+.50),-.10),
    'ne':(823771,(+.65,+.50),+.10),
    'sw':(385309,(-.65,-.50),+.10),
    'se':(493719,(+.65,-.50),-.10),
}
MODES=('d5','d10','mix6','mix75','pulse')
# d5 and d10 always delay by one and two 5 ms ticks respectively.
# mix6, mix75: independent packet delay 10 ms with probability 20%, 50%.
# pulse: deterministic blocks of 8 quick + 2 slow packets. Average ~6 ms.
FORMS=('roll','walk')
VALIDATION=tuple((form,case,mode) for form in FORMS for case in HELD for mode in MODES)


def held_config(case):
    seed,bias,heading=HELD[case]
    return dict(seed=seed,bias_mm=bias,yaw_bias_deg=heading,noise_mm=2.,
                yaw_noise_deg=.5,speed_noise_mm_s=3.,delay_steps=2)


if __name__=='__main__':
    path=Path(__file__).resolve()
    print('Predeclared validation: 4 unseen seeds x 2 forms x 5 lag schedules =',len(VALIDATION))
    print('condition sha256',sha256(path.read_bytes()).hexdigest())
