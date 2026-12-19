"""Development-only mirrored bias cases. Seeds distinct from the sealed test set."""
from protocol import HELD
from candidates import PLANS
from rollout import run,config
import argparse
TEST={
 'mirrorB':(937,(-.65,-.50),+.10),
 'mirrorD':(8210,(+.65,-.50),-.10),
 'east':(31709,(+.65,+.50),+.10),
 'west':(11933,(-.65,+.50),-.10),
}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('plans',nargs='+',choices=PLANS)
    parser.add_argument('--cases',nargs='+',default=['mirrorB','mirrorD'],choices=TEST)
    parser.add_argument('--lags',nargs='+',default=['mix75'])
    parser.add_argument('--form',default='roll',choices=('roll','walk'))
    args=parser.parse_args()
    for label in args.plans:
        for mode in args.lags:
            for case in args.cases:
                seed,bias,yaw=TEST[case]
                assert seed not in {s[0] for s in HELD.values()}
                scenario=config('biasB')
                scenario.update(seed=seed,bias_mm=bias,yaw_bias_deg=yaw)
                run(args.form,case,mode,label,PLANS[label],scenario)
