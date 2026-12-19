"""Read-only, offline A/B of the FT servo target interface. No device imports."""
from collections import deque
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import tomllib

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]/'MicroDuck'
LINE=HERE.parent/'line_precision'
CAL=ROOT/'12_复刻参考/microduck-replica/software/image/calib/hd1910-calibration.option-a.toml'
sys.path[:0]=[str(LINE),str(ROOT/'15_双形态具身控制')]
import numpy as np
import plant
from precision_stop import PrecisionStop
from stop_test import config,report

TICK=math.tau/4096

class HeldControl:
    """Controller gets a Frame only. No plant, MjData or scoring handles."""
    def __init__(self,policy,names,hz,encoding,delay=0,extras=None):
        calibration=tomllib.loads(CAL.read_text(encoding='utf8'))['joints']
        calibration=[j for j in calibration if (j['name'],j['id']) != ('mouth',34)]
        if [j['name'] for j in calibration]!=list(names):
            raise ValueError('HD1910 order does not match the 14 model actuators')
        if hz not in (50,75,100,200):
            raise ValueError('Target rate must be 50, 75, 100 or 200 Hz')
        self.zero=np.array([j['zero_raw'] for j in calibration])
        self.sign=np.array([j['direction'] for j in calibration])
        self.ids=[j['id'] for j in calibration]
        self.rate=hz
        self.last_tick=0
        self.encoding=encoding
        self.tick=self.packets=0
        self.delay=delay
        self.policy=policy
        self.last=None
        self.queue=[]
        self.options=extras or {}
        if self.options.get('amp') is not None:
            if policy.walk:raise ValueError('Optional amplitude is for rollers only')
            policy.amp=float(self.options['amp'])
        self.filt=deque(maxlen=self.options.get('smoothing',1))
        self.max_tick_error=0.
        self.peak_target_rate=0.
        self.low=4095
        self.high=0
        self.prev_delta=np.zeros(14)

    @property
    def events(self):
        return self.policy.events

    @property
    def brake_time(self):
        return self.policy.brake_time

    def quantize(self,q):
        if self.encoding=='float':
            return q
        x=self.zero+self.sign*q/TICK
        u=x+self.prev_delta if self.encoding=='diffuse' else x
        raw=np.rint(u)
        if self.encoding=='diffuse':
            self.prev_delta=u-raw
        lo,hi=raw.min(),raw.max()
        if lo<0 or hi>4095:
            raise ValueError('Raw position outside one-turn interval')
        self.low=min(self.low,int(lo))
        self.high=max(self.high,int(hi))
        self.max_tick_error=max(self.max_tick_error,float(np.abs(raw-x).max()))
        return (raw-self.zero)*self.sign*TICK

    def act(self,frame):
        # Optional causal finite impulse response filter, applied only to input.
        # Project each past x,y into the current delayed frame using measured
        # velocities. No robot, model state or true arc crossing in the feedback.
        if self.filt.maxlen>1:
            if self.filt:
                dx,dy=self.filt[-1][-2:]
            else:
                dx=dy=0.
            dx+=frame.vx*.005
            dy+=frame.vy*.005
            self.filt.append((frame.x-dx,frame.y-dy,dx,dy))
            x=sum(t[0] for t in self.filt)/len(self.filt)+dx
            y=sum(t[1] for t in self.filt)/len(self.filt)+dy
            frame=frame._replace(x=x,y=y)
        q=self.policy.act(frame)
        if self.options.get('steer',1.)!=1.:
            if self.policy.walk:raise ValueError('Steering trim is for rollers only')
            # Recover -bias*sin(w)*scale common to the two hips. Cancel
            # the opposite leans and half the two knee lifts exactly.
            z=q-self.policy.zero
            d=.5*(z[2]+z[11]-.5*(z[3]+z[12]))*(self.options['steer']-1)
            q[2]+=d
            q[11]+=d
            q[4]-=d
            q[13]-=d
        if not self.tick or self.tick*self.rate//200!=(self.tick-1)*self.rate//200:
            target=self.quantize(q)
            if self.last is not None:
                self.peak_target_rate=max(self.peak_target_rate,float(np.max(abs(target-self.last)))*200/(self.tick-self.last_tick))
            self.last_tick=self.tick
            self.last=target
            self.packets+=1
        self.tick+=1
        if self.delay:
            if not self.queue:
                self.queue=[self.policy.zero.copy()]*self.delay
            self.queue.append(self.last)
            return self.queue.pop(0)
        return self.last


def single(form,hz,encoding,scenario,profile='standard',delay=0,options=None,name=None):
    key=name or f'{form}_{hz}_{encoding}_{scenario}_{profile}_d{delay}'
    if options and options.get('smoothing',1)>1:
        key+='_f'+str(options['smoothing'])
    if options and options.get('amp') is not None:
        key+='_a'+str(round(options['amp']*1000))
    if options and options.get('steer',1.)!=1.:
        key+='_s'+str(round(options['steer']*1000))
    output=HERE/'results'
    output.mkdir(exist_ok=True)
    began=time.perf_counter()
    b=plant.make_plant('ft',form)
    cfg=config(scenario)
    c=PrecisionStop(b,profile=profile,**cfg)
    c.control=HeldControl(c.control,b.names,hz,encoding,delay,options)
    print('start',key,flush=True)
    try:
        while not c.done:
            c.step()
        scored=report(c)
        t=np.array(c.trace)
        last4=t[-801:]
        cx=c.control
        result=dict(key=key,form=form,hz=hz,encoding=encoding,profile=profile,scenario=scenario,delay=delay,
                    conditions=cfg,options=options,ids=cx.ids,packets=cx.packets,
                    max_quant_error_tick=cx.max_tick_error,peak_target_rad_s=cx.peak_target_rate,
                    raw_range=None if encoding=='float' else [cx.low,cx.high],
                    wall_s=time.perf_counter()-began,**scored)
        if cx.brake_time is not None and c.seconds-cx.brake_time>=4.49:
            result.update(last4_home_mm=float(last4[:,-1].max()),
                          stop_minus2_mm=float(last4[400,-1]))
        np.savez_compressed(output/(key+'.npz'),trace=t,columns=c.columns)
        (output/(key+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
        print(key,c.reason,c.lap_seconds,c.max_mm,c.stop_peak_mm,c.stop_mm,c.last4_speed_mm_s,
              round(result['wall_s'],1),flush=True)
        return result
    finally:
        b.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--hz',type=int,choices=[200,100,75,50],required=True)
    parser.add_argument('--enc',choices=['float','round','diffuse'],default='round')
    parser.add_argument('--delay',type=int,choices=range(0,5),default=0)
    parser.add_argument('--profile',choices=['standard','fast','robust'],default='standard')
    parser.add_argument('--forms',nargs='+',default=['roll','walk'])
    parser.add_argument('--cases',nargs='+',default=['exact','biasB'])
    parser.add_argument('--smoothing',type=int,choices=range(1,51),default=1)
    parser.add_argument('--amp',type=float,default=None)
    parser.add_argument('--steer',type=float,default=1.)
    args=parser.parse_args()
    for case in args.cases:
        for f in args.forms:
            single(f,args.hz,args.enc,case,args.profile,args.delay,dict(smoothing=args.smoothing,amp=args.amp,steer=args.steer))
