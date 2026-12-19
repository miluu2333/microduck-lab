from pathlib import Path
import time,torch,json,hashlib,zipfile
folder=next(Path('logs/rsl_rl/microduck_roller_course').glob('*_candidate-20261214-200003'))
for _ in range(90):
 p=max(folder.glob('model_*.pt'),key=lambda f:int(f.stem.split('_')[1]))
 if int(p.stem.split('_')[1])>=125:break
 time.sleep(2)
assert int(p.stem.split('_')[1])>=125
time.sleep(1)
with zipfile.ZipFile(p) as z: assert z.testzip() is None
obj=torch.load(p,map_location='cpu',weights_only=False)
print(p,list(obj),flush=True)
assert obj['iter']==int(p.stem.split('_')[1]) and 'actor_state_dict' in obj and 'critic_state_dict' in obj and any('optim' in k for k in obj)
def check(v):
 if isinstance(v,torch.Tensor): assert torch.isfinite(v).all()
 elif isinstance(v,dict):
  for x in v.values():check(x)
 elif isinstance(v,(list,tuple)):
  for x in v:check(x)
check(obj)
Path('reports/scale_parent.txt').write_bytes(p.as_posix().encode())
Path('reports/scale_parent.sha256').write_bytes((hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.as_posix()+'\n').encode())
