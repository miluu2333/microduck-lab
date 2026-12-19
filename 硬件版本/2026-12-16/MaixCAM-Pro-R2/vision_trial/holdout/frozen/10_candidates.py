"""Development cases only. No reference to held-out sensor seeds."""
from control import Plan,WALK
from dataclasses import replace
from pathlib import Path
import json
from dataclasses import asdict
PLANS={
 'old': Plan(),
 'position':Plan(align=True,lead=1.),
 'all':Plan(align=True,lead=1.,pitch=1.,phase=1.),
 'pitch':Plan(pitch=1.),
 'wide':Plan(amp=.24),
 'walk':WALK,
}
PLANS.update({
    'milder':Plan(steer=.90,lead=1.),
    'inner':Plan(amp=.20,steer=1.25,lead=1.),
    'firmer':Plan(amp=.23,lift=.27,lead=1.),
    'lag':Plan(amp=.22,phase=1.),
    'slip':Plan(amp=.22,hz=5.,lead=1.),
    'long':Plan(amp=.22,hz=5.95,lead=1.),
})
PLANS.update({
    'low':Plan(amp=.22,lift=.215,lead=1.),
    'low2':Plan(amp=.22,lift=.235,lead=1.),
    'low3':Plan(amp=.22,lift=.195,lead=1.),
    'phase1':Plan(amp=.22,gait_phase=-1.02,lead=1.),
    'phase2':Plan(amp=.22,gait_phase=-.82,lead=1.),
    'phase3':Plan(amp=.22,gait_phase=-.72,lead=1.),
})
PLANS.update({
    'harmonic':Plan(amp=.22,hz=6.25,lead=1.),
    'long3':Plan(amp=.22,hz=6.45,lead=1.),
    'long4':Plan(amp=.215,hz=6.25,lift=.225,lead=1.),
    'lowrate':Plan(amp=.195,hz=6.,lift=.195,lead=1.),
    'lowrate2':Plan(amp=.175,hz=5.95,lift=.17,lead=1.),
    'walkx':replace(WALK,align=True,lead=1.,window=12),
    'walkp':replace(WALK,align=True,lead=1.,phase=1.,pitch=1.,window=12),
})
PLANS.update({
    'mean':Plan(amp=.22,lift=.219,lead=1.,window=30),
    'meanx':Plan(amp=.22,lift=.219,lead=1.,window=30,align=True),
    'lowx':Plan(amp=.22,lift=.215,lead=1.,window=30,phase=1.),
    'min':Plan(amp=.215,lift=.212,lead=.9,window=36),
})
PLANS.update({
    'walklow':replace(PLANS['walkx'],amp=.145,lift=.160,window=30),
    'walklow2':replace(PLANS['walkx'],amp=.150,lift=.1675,window=30),
    'walkhalf':replace(PLANS['walkx'],pitch=.5,lead=.5,window=30),
})
PLANS.update({
    'walkhip':replace(PLANS['walkx'],hip=4.,window=24),
    'walkhiplow':replace(PLANS['walklow2'],hip=4.,window=24),
    'walkhip2':replace(PLANS['walkx'],hip=8.,window=24),
})
