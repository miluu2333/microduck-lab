"""Voltage sensitivity only. Offline FT/BAM private adapters; no motor or EDA transport.
Run a paired voltage at fixed JPEG, estimator noise, seed and transport. Does not alter the stored experiment.
"""
from pathlib import Path
import os,sys,math,datetime,json,hashlib,traceback,ctypes,gc,time
HOME=Path(__file__).resolve().parent
ROOT=HOME.parent.parent;VISION=ROOT/'vision_trial';MODEL=ROOT/'line_precision';APP=Path('D:/资料/MicroDuck/15_双形态具身控制')
sys.dont_write_bytecode=True
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
 os.environ[var]='1'
sys.path[:0]=[str(HOME),str(APP),str(VISION),str(MODEL)]
if os.name=='nt':
 kernel=ctypes.WinDLL('kernel32',use_last_error=True)
 kernel.GetCurrentProcess.restype=ctypes.c_void_p
 cur=ctypes.c_void_p(kernel.GetCurrentProcess())
 assert kernel.SetPriorityClass(cur,0x40),'could not set process priority to Idle'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
 with path.open('x',encoding='utf8')as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
def stamp():return datetime.datetime.now().astimezone().isoformat()
def guard():
 src=(MODEL/'precision_lap.py').read_text('utf8')
 assert src.count('np.isclose(bot.vin,6.)')==1
 # Locomotion supports 5.70–7.65 V. Retain an exact per-case voltage gate and all other original checks.
 return src.replace('R,H,L=','BENCH_VIN = 6.0\nR,H,L=',1).replace('np.isclose(bot.vin,6.)','np.isclose(bot.vin,BENCH_VIN,atol=1e-10,rtol=0)').replace('14-axis 6 V comparison model','14-axis model at the declared comparison voltage')
def init():
 private=HOME/'precision_lap.py'
 if not private.exists():private.write_text(guard(),encoding='utf8')
 assert private.read_text('utf8')==guard()
plan={'walk':'walkhip2','roll':'mean'}
test_volts=(6.,7.40,7.02,7.65,7.25,7.55)
def environment():
 protocol=json.loads((VISION/'holdout/protocol.json').read_text('utf8'))['protocol']
 sources=[VISION/t for t in 'queue_bridge.py ablation.py common.py visual_run.py pixels.py odometry.py'.split()]+[MODEL/'precision_lap.py',MODEL/'precision_stop.py',HOME/'precision_lap.py',Path(__file__),APP/'locomotion.py',APP/'arena.py',APP/'physics/ft_fit/geometry.json']+[ROOT/'actuation/robust'/t for t in ('control.py','delay.py','candidates.py','protocol.py')]
 return {'voltages':list(test_volts),'form':plan,'sensor_seed':914,'latency':'mix6','visual':'fusion_jpeg','noise':'gyro 0.003, accel 0.02, encoder 0.0005','prior':sha(VISION/'holdout/protocol.json'),'files':{str(p):sha(p)for p in sources}}
def runner(volts,form,seed=914,series='matched'):
 init()
 import duck_env,precision_lap
 assert Path(precision_lap.__file__).parent==HOME
 import queue_bridge as q,ablation,visual_run,plant,locomotion
 import numpy as np
 q.cv2.setNumThreads(1)
 assert form in plan and volts in test_volts and seed>=0 and seed<100000000
 reference=json.loads((HOME/'protocol.json').read_text('utf8'))
 assert environment()==reference['setup']
 precision_lap.BENCH_VIN=volts;tag=f'{round(100*volts):03d}'
 target=HOME/series/tag;target.mkdir(parents=True,exist_ok=True);file=f"queue_{plan[form]}_mix6_{seed}_fusion_jpeg_{form}"
 q.HERE=visual_run.HERE=target
 prefix=target/file
 before=plant.make_plant
 def spawn(engine,mode):
  assert engine=='ft' and mode==form
  b=plant._ft_factory()(mode,vin=volts)
  assert b.vin==volts and b.m.opt.timestep==.005 and b.m.nu==14
  motor=json.loads(locomotion.HD.read_text('utf8'))
  pred=volts*motor['kt']/motor['R']
  assert np.allclose(b.m.actuator_forcerange[:,1],pred,rtol=0,atol=1e-8)
  write(prefix.with_suffix('.plant.json'),dict(start=stamp(),vin=b.vin,torque_bound_nm=pred,names=b.names,step=b.m.opt.timestep,nq=b.m.nq,seed=seed,protocol=sha(HOME/'protocol.json'),source=sha(locomotion.HD)))
  return b
 plant.make_plant=spawn
 try:
  m=q.exercise(form,plan[form],'mix6',seed,'fusion_jpeg')
  measure=prefix.with_suffix('.npz')
  equivalent=None
  if volts==6.0 and seed==914:
   with np.load(VISION/(file+'.npz'))as ref,np.load(measure)as curr:
    equivalent={key:bool(np.array_equal(curr[key],ref[key]))for key in ['trace','target_rad','rgb','frame_step','input_frame']}
   assert all(equivalent.values()),equivalent
  write(prefix.with_suffix('.done.json'),dict(end=stamp(),vin=volts,complete=m['complete'],max_mm=m['max_mm'],home_mm=m['transport'].get('peak_radius_5ms_mm'),accepted=m['transport']['passed'],reproduction=equivalent,trace_sha256=sha(measure)))
 finally:
  plant.make_plant=before
  gc.collect()
if __name__=='__main__':
 init()
 if sys.argv[1]=='freeze':
  write(HOME/'protocol.json',dict(frozen=stamp(),setup=environment()));print(sha(HOME/'protocol.json'))
 elif sys.argv[1]=='rollout':
  for item in sys.argv[2:]:
   mode,v=item.split(':');value=float(v);print('START',stamp(),mode,value,flush=True);runner(value,mode);print('END',stamp(),mode,value,flush=True)
 else:raise SystemExit('freeze | rollout walk:7.40 roll:7.40')
