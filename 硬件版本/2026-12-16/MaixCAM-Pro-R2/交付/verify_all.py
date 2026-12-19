"""Read-only package checks. Requires Python 3.12, numpy, optional cv2 for optical extras."""
from pathlib import Path
import subprocess,sys,os,importlib.util,json
ROOT=Path(__file__).resolve().parent
def run(script,*flags):
 p=ROOT/script
 print('===',script,*flags,flush=True)
 if not p.resolve().is_relative_to(ROOT):raise ValueError(p)
 subprocess.run([sys.executable,'-B',p.name,*flags],cwd=p.parent,check=True,env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
if __name__=='__main__':
 run('archive_check.py')
 for s in ['verify_portable.py','verify_mating.py','verify_power.py','verify_handwire.py','verify_startup.py','test_offline.py']:run('核对数据/'+s)
 run('精度数据/verify_export.py')
 run('精度数据/test_assess.py')
 run('精度数据/分路压降/check.py')
 if importlib.util.find_spec('cv2')is not None:
  run('精度数据/标定与电压/verify.py','--pixels')
  run('精度数据/标定与电压/board_replay.py')
 else:
  run('精度数据/标定与电压/verify.py')
  print('OpenCV not available. Pixel-level and calibration board checks skipped.')
 run('连续任务数据/journey_report.py')
 run('连续任务数据/verify_observations.py')
 run('连续任务数据/失败回归/verify_replay.py')
 print('Saved-record audit complete. The physical robot and PCB are NOT certified.')

