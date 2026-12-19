"""Resource and path setup. Run one low-priority process, pinned to one logical CPU."""
from pathlib import Path
import sys, os, ctypes
from ctypes import wintypes as wt
sys.dont_write_bytecode=True
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
HERE=Path(__file__).resolve().parent
PREC=HERE.parent/'precision'
sys.path.insert(0,str(PREC))
import precision_env

class _Memory(ctypes.Structure):
    _fields_=[('length',wt.DWORD),('load',wt.DWORD)]+[(name,ctypes.c_ulonglong)
               for name in ('total','avail','totalpage','availpage','totalv','availv','availx')]

class _Process(ctypes.Structure):
    _fields_=[('length',wt.DWORD),('faults',wt.DWORD)]+[(name,ctypes.c_size_t)
              for name in ('peak','rss','qpa','qpb','qpc','qpd','pages','peakpages','private')]

def _require(ret):
    if not ret:
        raise ctypes.WinError(ctypes.get_last_error())

if os.name!='nt':
    raise RuntimeError('The single-CPU and memory checks in this runner require Windows')
kernel=ctypes.WinDLL('kernel32',use_last_error=True)
psapi=ctypes.WinDLL('psapi',use_last_error=True)
handle=ctypes.c_void_p(-1)
def configure():
    _require(kernel.SetPriorityClass(handle,0x40))  # IDLE_PRIORITY_CLASS
    allowed,system=ctypes.c_size_t(),ctypes.c_size_t()
    _require(kernel.GetProcessAffinityMask(handle,ctypes.byref(allowed),ctypes.byref(system)))
    mask=1<<14 if allowed.value&(1<<14) else allowed.value & -allowed.value
    _require(kernel.SetProcessAffinityMask(handle,ctypes.c_size_t(mask)))
    return mask.bit_length()-1

def memory(check=False):
    s=_Memory()
    s.length=ctypes.sizeof(s)
    _require(kernel.GlobalMemoryStatusEx(ctypes.byref(s)))
    p=_Process()
    p.length=ctypes.sizeof(p)
    _require(psapi.GetProcessMemoryInfo(handle,ctypes.byref(p),p.length))
    result=dict(available_mb=round(s.avail/2**20,1),peak_mb=round(p.peak/2**20,1),
                resident_mb=round(p.rss/2**20,1),private_mb=round(p.private/2**20,1))
    if check and (s.avail < 2048*2**20 or max(p.rss,p.private)>450*2**20):
        raise MemoryError(result)
    return result

