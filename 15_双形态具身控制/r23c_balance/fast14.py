"""Local search accelerator. Use Python BAM for final measurements.

After sim.reset(), call Fast.reset(). Do not interleave Python and C steps.
Parameters are copied on reset, and C state belongs to this instance only.
"""
import ctypes as ct
from pathlib import Path
import mujoco as mj
import numpy as np

if mj.__version__ != '4.0.1':
    raise RuntimeError('Recompile against the installed MuJoCo headers and check the ABI')
_lib = ct.CDLL(str(Path(mj.__file__).with_name('mujoco.dll')))
_acc = ct.CDLL(str(Path(__file__).with_name('head_search.dll')))
_advance = _acc.advance
_advance.argtypes = [ct.c_void_p]*6 + [ct.c_int]
_advance.restype = ct.c_int
_step = ct.cast(_lib.mj_step, ct.c_void_p)
_names = ('kt error_gain_ratio R max_velocity friction_base friction_stribeck '
          'load_friction_motor load_friction_external load_friction_motor_stribeck '
          'load_friction_external_stribeck load_friction_motor_quad '
          'load_friction_external_quad dtheta_stribeck alpha friction_viscous').split()


class Fast:
    def __init__(self, sim):
        self.sim = sim
        b = sim.bam
        if ((sim.m.nq, sim.m.nv, sim.m.nu) != (21, 20, 14)
                or list(b.qpos_indexes) != list(range(7, 21))
                or list(b.dof_indexes) != list(range(6, 20))
                or list(b.act_indexes) != list(range(14))
                or b.model.name != 'm6' or b.model.actuator.max_current is not None):
            raise ValueError('Unsupported servo or joint configuration')
        self.param = np.empty(21)
        self.state = np.zeros(29)
        self._args = (sim.m._address, sim.d._address, _step, self.param.ctypes.data, self.state.ctypes.data)
        self.reset()

    def reset(self):
        b = self.sim.bam
        model = b.model
        a = model.actuator
        self.param[:15] = [getattr(model,k).value for k in _names]
        self.param[15:] = [a.kp,a.error_gain,a.max_pwm,a.vin,b.vin_drop_resistance or 0,b.vin_min or 0]
        self.state[0] = self.sim.d.time
        self.state[1:15] = self.sim.d.qpos[7:21]
        self.state[15:] = 0
        if getattr(a, 'duty_cycle', None) is not None:
            self.state[15:] = a.duty_cycle

    def step(self, target, n=4):
        target = np.ascontiguousarray(target, dtype=np.float64)
        if target.shape != (14,) or n < 0:
            raise ValueError('Expected a 14-vector and nonnegative substeps')
        if _advance(*self._args, target.ctypes.data, n):
            raise RuntimeError('Unexpected MuJoCo model layout')

