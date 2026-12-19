"""Compare NumPy and native velstand on the same IMU and physical UART loopback."""
import argparse
import ctypes
import math
from pathlib import Path
import signal
import time

import numpy as np

from maixcam_minimal import (
    PWM, Velstand, emit, exchange, imu, pause_ui, qmi8658, run_phase,
    serial_loopback, stats, stop_process, valid_imu,
)


class NativeVelstand:
    """Float32 inference with a reusable output buffer. Consume before the next call."""

    def __init__(self, library, reference):
        arrays = [reference.mean, reference.divisor]
        if [a.shape for a in arrays] != [(61,), (61,)] or [
            (w.shape, b.shape) for w, b in reference.layers
        ] != [((512, 61), (512,)), ((256, 512), (256,)), ((128, 256), (128,)), ((14, 128), (14,))]:
            raise ValueError('Model layout does not match the native kernel')
        for weight, bias in reference.layers:
            arrays.extend((weight.ravel(order='C'), bias))
        self.parameters = np.ascontiguousarray(np.concatenate(arrays), dtype=np.float32)
        self.output = np.empty(14, dtype=np.float32)
        self.library = ctypes.CDLL(str(library.resolve()))
        self.predict = self.library.velstand_predict
        self.predict.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float32, shape=(61,), flags=('C_CONTIGUOUS', 'ALIGNED')),
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.predict.restype = None
        self.params_address = self.parameters.ctypes.data
        self.output_address = self.output.ctypes.data

    def __call__(self, obs):
        self.predict(obs, self.params_address, self.output_address)
        return self.output


def validate_native(policy, observations, expected, library):
    computed = np.stack([policy(obs).copy() for obs in observations])
    np.testing.assert_allclose(computed, expected, rtol=2e-4, atol=2e-4)
    emit(event='native_validated', library=library.name, fixtures=len(observations),
         max_abs_error=float(np.max(np.abs(computed - expected))))


def load_fixtures(bundle):
    with np.load(bundle, allow_pickle=False) as archive:
        observations = np.ascontiguousarray(archive['fixture_obs'], dtype=np.float32)
        return observations, archive['fixture_actions']


def time_models(policies, fixtures):
    """Alternate order by fixture so each implementation sees similar load."""
    samples = {name: [] for name, _ in policies}
    for index in range(1200):
        obs = fixtures[index % len(fixtures)]
        order = policies if index % 2 == 0 else reversed(policies)
        for name, policy in order:
            start = time.monotonic_ns()
            policy(obs)
            samples[name].append(time.monotonic_ns() - start)
    emit(event='model_only', samples_per_model=1200, milliseconds={k: stats(v) for k, v in samples.items()})


def main(args):
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop_process)
    original_backlight = PWM.read_text().strip()
    reference = Velstand(args.bundle, args.onnx)
    native = NativeVelstand(args.library, reference)
    observations, expected = load_fixtures(args.bundle)
    validate_native(native, observations, expected, args.library)

    try:
        with pause_ui():
            PWM.write_text('0\n')
            time_models([('numpy', reference), ('native', native)], observations)
            if args.model_only:
                return
            sensor = qmi8658.QMI8658(acc_odr=imu.AccOdr.ACC_ODR_250,
                                     gyro_odr=imu.GyroOdr.GYRO_ODR_250,
                                     gyro_scale=imu.GyroScale.GYRO_SCALE_250DPS, block=True)
            time.sleep(.35)
            sample = sensor.read()
            if not valid_imu(sample) or not .5 < math.hypot(*sample[:3]) < 1.5:
                raise RuntimeError(f'Invalid initial QMI8658 sample: {sample}')
            emit(event='imu_detected', first_sample=sample)
            with serial_loopback() as fd:
                if not exchange(fd, bytes(range(256))):
                    raise RuntimeError('Physical UART1 jumper is required for the benchmark')
                for hz in args.hz:
                    period_ns = round(1e9 / hz)
                    policies = [('numpy', reference), ('native', native)]
                    if hz != 50:
                        policies.reverse()
                    for name, policy in policies:
                        run_phase(f'{name}_{hz}hz', args.samples, fd, sensor, policy, period_ns=period_ns)
    finally:
        PWM.write_text(original_backlight + '\n')
        emit(event='backlight_final', enabled=PWM.read_text().strip())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('onnx', type=Path)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('library', type=Path)
    parser.add_argument('--samples', type=int, default=750)
    parser.add_argument('--hz', type=int, nargs='+', default=[50, 75, 100])
    parser.add_argument('--model-only', action='store_true')
    main(parser.parse_args())
