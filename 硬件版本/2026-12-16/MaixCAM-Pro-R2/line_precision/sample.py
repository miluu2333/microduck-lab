from gaitlab import *
import io
from contextlib import redirect_stdout
def trial(b,cfg,t=3.,cls=Wave,tag=None):
    with redirect_stdout(io.StringIO()):
        m,path,e,a,tr,q=one(b,cap=t,cls=cls,tag=tag,**cfg)
    yaw=np.unwrap(tr[:,3])
    n=round(200/cfg['hz'])
    rad=np.array([projection(x,y)[1] for x,y in path[:-1,1:3]])
    he=np.unwrap(yaw-rad)
    avg=lambda v:np.convolve(v,np.full(n,1/n),mode='valid')
    u=avg(he)
    k=max(0,len(u)-round((m['seconds']-.65)*200))
    rate=(avg(yaw)[-1]-avg(yaw)[k])/(max(1,len(u)-1-k)*.005)
    peak=max(abs(e[n:]-avg(e)[:-1]))
    vi=np.mean(tr[k:,5])
    side=avg(-tr[:,4]-he*tr[:,5])[k:].mean()
    out=[m['seconds'],m['last_progress_m'],vi*1000,m['max_mm'],m['rms_mm'],peak,e.mean(),u[-1]*57.296,rate*57.296,side*1000,np.std(u)*57.296]
    return out,(m,path,e,a,tr,q)
def brief(probes,bot,t,**cfg):
    print('form t s vx_mm emax rms swing bias heading yawrate side jitter')
    for item in probes:
        c={**cfg,**item}
        o,_=trial(bot,c,t)
        print(bot.form,' '.join('%.2f'%v for v in o),item,flush=True)
if __name__=='__main__':
    b=plant.make_plant('ft',sys.argv[1])
    cfg=dict(lean=.09,posture=1.6,bal=.06,hz=5.5,amp=.2,lift=.25,phase=-.92)
    brief([{}]+[{k:s} for k in ['bias','trim','steer','side'] for s in [.025,.055]],b,3.4,**cfg)
