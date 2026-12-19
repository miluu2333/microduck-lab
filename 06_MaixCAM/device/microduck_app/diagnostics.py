"""On-device checks using the existing, validated velstand CPU kernel."""
from pathlib import Path
import time


def run():
    import numpy as np
    from maixcam_minimal import Velstand, imu, qmi8658, valid_imu
    from maixcam_native_bench import NativeVelstand, load_fixtures, validate_native

    root = Path(__file__).resolve().parent
    bundle = root / 'velstand.npz'
    library = root / 'libvelstand.so'
    observations, expected = load_fixtures(bundle)
    reference = Velstand(bundle, root / 'velstand.onnx')
    model = NativeVelstand(library, reference)
    validate_native(model, observations, expected, library)

    sensor = qmi8658.QMI8658(acc_odr=imu.AccOdr.ACC_ODR_250,
                             gyro_odr=imu.GyroOdr.GYRO_ODR_250,
                             gyro_scale=imu.GyroScale.GYRO_SCALE_250DPS, block=False)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        sample = sensor.read()
        if valid_imu(sample) and 0.5 < float(np.linalg.norm(sample[:3])) < 1.5:
            count = len(observations)
            print(f'Micro Duck diagnostics passed ({count} fixtures, IMU OK)', flush=True)
            return count
        time.sleep(0.1)
    raise RuntimeError('QMI8658 did not provide a valid sample within five seconds')
