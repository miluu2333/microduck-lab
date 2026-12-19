"""Process-local Windows low-priority dispatch for offline tests only."""
import os,runpy,sys
from pathlib import Path
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
if os.name=='nt':
    import ctypes
    from ctypes import wintypes
    api=ctypes.WinDLL('kernel32',use_last_error=True)
    api.GetCurrentProcess.restype=wintypes.HANDLE
    api.SetPriorityClass.argtypes=[wintypes.HANDLE,wintypes.DWORD]
    api.SetPriorityClass.restype=wintypes.BOOL
    if not api.SetPriorityClass(api.GetCurrentProcess(),0x4000):
        raise ctypes.WinError(ctypes.get_last_error())
if __name__=='__main__':
    sys.argv.pop(0)
    if sys.argv[0] not in ('trial2.py','contact_diag.py','lock2.py','reproduce2.py','test2.py','verify2.py'):
        raise ValueError('Unsupported simulation task')
    runpy.run_path(str(Path(__file__).resolve().parent/sys.argv[0]),run_name='__main__')
