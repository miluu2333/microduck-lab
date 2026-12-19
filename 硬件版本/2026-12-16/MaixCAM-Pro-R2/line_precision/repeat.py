"""Recreate FT camera, reference and closed-loop measurements in this folder."""
from evaluate import candidate, BASE
from bench import camera
from replay import replay
from validate import validate, CASES
from summary import write

WALK=dict(channel='flat',rate_ff=.12,gain=.28,cross=10,hz=5.6,amp=.155,lift=.175,phase=-1.1,
          correct=dict(approach=(28,0,0,.075),exit_rate=(-28,0.,0.,.075)))
ROLL=dict(channel='bias',rate_ff=1.2,kp=10.,kd=.15,gain=1.5,cross=50.)

if __name__=='__main__':
    # Use fresh FT plants every time. Avoid resetting a mid-run plant.
    for f,tag,cfg in [('walk','servo4',WALK),('roll','servo0',ROLL)]:
        camera(f)
        candidate(f,{**BASE,**cfg},tag,550)
        replay(tag,f)
        for case in CASES:
            validate(f,case)
    write()
    import plot
