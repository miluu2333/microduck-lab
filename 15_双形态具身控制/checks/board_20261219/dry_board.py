"""Run installed app in VLA mode. Only sink is a dedicated Unix datagram socket."""
import os,sys,json,time,hashlib
from pathlib import Path
import numpy as np
root=Path('/maixapp/apps/microduck')
sys.path.insert(0,str(root))
from maixcam_minimal import Velstand
from maixcam_native_bench import NativeVelstand,load_fixtures,validate_native
from live_modes import LiveModes
from gait_input import GaitInput
token=sys.stdin.readline().strip()
assert len(token)>=24
os.environ['MICRODUCK_LAN_TOKEN']=token
path=str(Path.cwd()/('sink-%d.sock'%os.getpid()))
os.environ['MICRODUCK_COMMAND_SOCKET']=path
bundle=root/'velstand.npz'
ref=Velstand(bundle,root/'velstand.onnx')
lib=root/'libvelstand.so'
model=NativeVelstand(lib,ref)
validate_native(model,*load_fixtures(bundle),lib)
with np.load('mini_vla.npz',allow_pickle=False) as f:
    w,b,u,c=[f[k] for k in ('W1','b1','W2','b2')]
features=np.load('inputs.npy',allow_pickle=False)
results=np.clip(np.tanh(features@w+b)@u+c,-1.,1.)
print(json.dumps(dict(event="mini",params=sum(i.size for i in (w,b,u,c)),sha=hashlib.sha256(Path('mini_vla.npz').read_bytes()).hexdigest(),output=results.tolist())))
g=GaitInput(path)
class FixtureModes(LiveModes):
    def _camera_loop(self):
        photos=np.load("cards.npz",allow_pickle=False)
        cards=[photos[k].tobytes() for k in photos.files]
        seq=0
        while not self.close_event.wait(.17):
            with self.lock:
                if self.mode=="vla":
                    seq+=1
                    self.latest.append((self.session,seq,time.monotonic(),cards[seq%len(cards)]))
a=FixtureModes() if sys.argv[1]=="fixture" else LiveModes()
try:
    assert a.output_path==path
    a.select('vla')
    assert a.lan
    print('READY',flush=True)
    end=time.monotonic()+45
    prev=None
    obs=np.zeros(61,np.float32)
    obs[5]=-1.
    count=0
    while time.monotonic()<end:
        cmd=g.apply_velstand(obs)
        t=time.monotonic()
        action=model(obs)
        dt=(time.monotonic()-t)*1000
        assert len(action)==14 and np.isfinite(action).all()
        state=a.state()
        sig=(state['last_seq'],*obs[48:51].tolist())
        if sig!=prev:
            print(json.dumps(dict(event='sink',seq=sig[0],vel=sig[1:],at=t,until=g.twist_until if g.twist_until>0 else 0,model_ms=dt,actions=action.tolist())),flush=True)
            prev=sig
        count+=1
        if Path('finish').exists():break
        time.sleep(.009)
    print(json.dumps(dict(event='end',cycles=count,zero=bool(np.all(obs[48:51]==0)))),flush=True)
finally:
    a.close()
    g.close()
