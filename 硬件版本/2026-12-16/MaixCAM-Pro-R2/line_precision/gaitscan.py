from gaitlab import *
import itertools,csv,contextlib,io
def scan(f):
    bot=plant.make_plant('ft',f)
    with open(HERE/('sweep_'+f+'.csv'),'w',newline='') as fhandle:
        out=csv.writer(fhandle)
        out.writerow(['amp','lift','hz','phase','s','peak','rms','sway','avg','yaw','hp','pitch','roll'])
        for amp,lift,hz,phase in itertools.product([.18,.24,.1,.135],[.115,.18,.25],[4.5,3.2,5.2],[-1.25,-.85]):
            cfg=dict(amp=amp,lift=lift,hz=hz,phase=phase,lean=.09,posture=1.6,bal=.06)
            with contextlib.redirect_stdout(io.StringIO()):
                m,path,e,a,tr,q=one(bot,cap=2.5,**cfg)
            n=round(200/hz)
            hp=e[n:]-np.convolve(e,np.full(n,1/n),mode='valid')[:-1]
            out.writerow([amp,lift,hz,phase,m['last_progress_m'],m['max_mm'],m['rms_mm'],np.std(e[round(n/2):]-e[:-round(n/2)])*.5,e.mean(),a[-1,4],max(abs(hp)),max(abs(tr[:,2])),max(abs(tr[:,1]))])
            fhandle.flush()
    bot.close()
if __name__=='__main__':scan(sys.argv[1])
