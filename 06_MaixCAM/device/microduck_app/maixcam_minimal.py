"""MaixCAM Pro 50 Hz benchmark with QMI8658, UART1 loopback and velstand."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import select
import signal
import struct
import termios
import time

import numpy as np
from maix import pinmap
from maix.ext_dev import imu, qmi8658

PWM = Path('/sys/class/pwm/pwmchip8/pwm2/enable')
UI = {'/maixapp/apps/launcher/launcher_daemon', '/maixapp/apps/launcher/launcher',
      '/maixapp/apps/settings/settings', '/usr/bin/maixvision_server', '/usr/bin/input-event-daemon'}
PERIOD_NS = 20_000_000
UART = '/dev/ttyS1'
PINS = (('A18', 'UART1_RX'), ('A19', 'UART1_TX'))


def emit(**data):
    print(json.dumps(data), flush=True)


class Velstand:
    def __init__(self, bundle, onnx_path):
        with np.load(bundle, allow_pickle=False) as archive:
            original_hash = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
            if archive['onnx_sha256'].item() != original_hash:
                raise ValueError('Source ONNX SHA-256 differs from the exported model')
            self.mean = archive['mean']
            self.divisor = archive['divisor']
            self.layers = [(archive[f'w{i}'], archive[f'b{i}']) for i in range(4)]
            obs, reference = archive['fixture_obs'], archive['fixture_actions']
        action = np.stack([self(row) for row in obs])
        np.testing.assert_allclose(action, reference, rtol=2e-4, atol=2e-4)
        emit(event='model_validated', sha256=original_hash, fixtures=len(obs),
             max_abs_error=float(np.max(np.abs(action-reference))))

    def __call__(self, obs):
        x = (obs - self.mean) / self.divisor
        for i, (weight, bias) in enumerate(self.layers):
            x = weight.dot(x) + bias
            if i != len(self.layers) - 1:
                negative = x < 0
                x[negative] = np.expm1(x[negative])
        return x


@contextmanager
def serial_loopback():
    fd = os.open(UART, os.O_RDWR | os.O_NONBLOCK | os.O_NOCTTY)
    old = termios.tcgetattr(fd)
    controls = [(pin, pinmap.get_pin_function(pin)) for pin, _ in PINS]
    try:
        for pin, function in PINS:
            pinmap.set_pin_function(pin, function)
            if pinmap.get_pin_function(pin) != function:
                raise RuntimeError(f'{pin} did not switch to {function}')
        raw = termios.tcgetattr(fd)
        speed = termios.B1000000
        raw[:6] = [0, 0, termios.CS8 | termios.CREAD | termios.CLOCAL, 0, speed, speed]
        raw[6][termios.VMIN], raw[6][termios.VTIME] = 1, 0
        termios.tcsetattr(fd, termios.TCSANOW, raw)
        if termios.tcgetattr(fd)[4:6] != [speed, speed]:
            raise RuntimeError('UART baud readback mismatch')
        termios.tcflush(fd, termios.TCIOFLUSH)
        yield fd
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSANOW, old)
        finally:
            os.close(fd)
            for pin, function in reversed(controls):
                pinmap.set_pin_function(pin, function)
        emit(event='serial_restored', pins=controls)


def exchange(fd, payload):
    sent = 0
    received = bytearray()
    deadline = time.monotonic() + 0.06
    while len(received) < len(payload):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        readable, writable, _ = select.select([fd], [fd] if sent < len(payload) else [], [], remaining)
        if writable:
            try:
                sent += os.write(fd, payload[sent:])
            except BlockingIOError:
                pass
        if readable:
            try:
                received.extend(os.read(fd, 4096))
            except BlockingIOError:
                pass
    if received != payload:
        termios.tcflush(fd, termios.TCIOFLUSH)
        return False
    return True


def processes_to_pause():
    pids = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            path = os.readlink(proc / 'exe')
            state = (proc / 'status').read_text().split('State:', 1)[1].split()[0]
        except OSError:
            continue
        if path in UI and state not in ('T', 't', 'Z'):
            pids.append((int(proc.name), path))
    return pids


@contextmanager
def pause_ui():
    paused = []
    try:
        for pid, path in processes_to_pause():
            try:
                os.kill(pid, signal.SIGSTOP)
                paused.append((pid, path))
            except ProcessLookupError:
                pass
        emit(event='ui_paused', processes=paused)
        yield
    finally:
        for pid, path in reversed(paused):
            try:
                if os.readlink(f'/proc/{pid}/exe') == path:
                    os.kill(pid, signal.SIGCONT)
            except OSError:
                pass
        emit(event='ui_resumed')


def cpu_sample():
    with open('/proc/stat') as source:
        counts = [int(x) for x in source.readline().split()[1:9]]
    return sum(counts), counts[3] + counts[4], time.process_time()


def stats(series):
    if not series:
        return None
    ordered = sorted(series)
    return {name: round(ordered[index] / 1e6, 3) for name, index in (
        ('p50', math.ceil(len(ordered) * .5) - 1),
        ('p99', math.ceil(len(ordered) * .99) - 1), ('max', -1))}


def run_phase(name, count, fd=None, sensor=None, policy=None, *, period_ns=PERIOD_NS):
    rng = random.Random(6150)
    request = rng.randbytes(30)
    simulated_reply = rng.randbytes(264)
    output = bytearray(rng.randbytes(89))
    obs = np.zeros(61, dtype=np.float32)
    obs[5] = -1
    durations = {key: [] for key in ('wake', 'imu', 'uart', 'model', 'tick')}
    missed = late = uart_fail = imu_fail = model_fail = 0
    ended = time.monotonic_ns()
    start_cpu = cpu_sample()
    brightness_start = PWM.read_text().strip()
    start = time.monotonic_ns()
    for index in range(count):
        slot = start + index * period_ns
        slack = slot - time.monotonic_ns()
        if slack > 0:
            time.sleep(slack / 1e9)
        opened = time.monotonic_ns()
        if opened >= slot + period_ns:
            missed += 1
            continue
        durations['wake'].append(opened - slot)
        if sensor is not None:
            before = time.monotonic_ns()
            sample = sensor.read()
            got = time.monotonic_ns()
            if valid_imu(sample):
                acc = math.sqrt(sum(value * value for value in sample[:3]))
                if acc > 1e-6:
                    obs[:3] = tuple(math.radians(value) for value in sample[3:6])
                    obs[3:6] = tuple(value / acc for value in sample[:3])
                else:
                    imu_fail += 1
            else:
                imu_fail += 1
            durations['imu'].append(got - before)
        uart_time = 0
        if fd is not None:
            before = time.monotonic_ns()
            uart_fail += not exchange(fd, request)
            time.sleep(.001)
            uart_fail += not exchange(fd, simulated_reply)
            uart_time = time.monotonic_ns() - before
        if policy is not None:
            before = time.monotonic_ns()
            action = policy(obs)
            durations['model'].append(time.monotonic_ns() - before)
            if np.isfinite(action).all():
                obs[34:48] = action
                struct.pack_into('<14f', output, 0, *action)
            else:
                model_fail += 1
        if fd is not None:
            before = time.monotonic_ns()
            uart_fail += not exchange(fd, output)
            durations['uart'].append(uart_time + time.monotonic_ns() - before)
        ended = time.monotonic_ns()
        durations['tick'].append(ended - slot)
        late += ended > slot + period_ns
    end_cpu = cpu_sample()
    total_cpu = end_cpu[0] - start_cpu[0]
    emit(event='phase', name=name, scheduled=count, period_ms=period_ns / 1e6, backlight_start=brightness_start,
         backlight_end=PWM.read_text().strip(), late=late, skipped=missed, imu_errors=imu_fail,
         uart_errors=uart_fail, model_errors=model_fail, milliseconds={key: stats(s) for key, s in durations.items()},
         board_active_percent=round(100 * (1 - (end_cpu[1] - start_cpu[1]) / total_cpu), 1) if total_cpu else None,
         benchmark_cpu_percent=round(100 * (end_cpu[2] - start_cpu[2]) * 1e9 / (max(ended, time.monotonic_ns()) - start), 1))


def valid_imu(sample):
    return len(sample) in (6, 7) and all(math.isfinite(x) for x in sample[:6])


def stop_process(*_):
    raise KeyboardInterrupt


def main(args):
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop_process)
    original_backlight = PWM.read_text().strip()
    policy = Velstand(args.bundle, args.onnx)
    sensor = qmi8658.QMI8658(acc_odr=imu.AccOdr.ACC_ODR_250,
                             gyro_odr=imu.GyroOdr.GYRO_ODR_250,
                             gyro_scale=imu.GyroScale.GYRO_SCALE_250DPS,
                             block=True)
    time.sleep(.35)
    timeout = time.monotonic() + 2
    sample = sensor.read()
    while time.monotonic() < timeout and (not valid_imu(sample) or not .5 < math.hypot(*sample[:3]) < 1.5):
        time.sleep(.02)
        sample = sensor.read()
    if not valid_imu(sample) or not .5 < math.hypot(*sample[:3]) < 1.5:
        raise RuntimeError(f'Invalid initial QMI8658 sample: {sample}')
    emit(event='imu_detected', first_sample=sample, cpu_count=os.cpu_count())
    completed = False
    try:
        with serial_loopback() as fd:
            if not exchange(fd, bytes(range(256))):
                raise RuntimeError('Physical UART1 jumper is required for the benchmark')
            if not args.headless_only:
                PWM.write_text('1\n')
                run_phase('screen_on_full', args.samples, fd, sensor, policy)
                PWM.write_text('0\n')
                run_phase('backlight_off_full', args.samples, fd, sensor, policy)
            with pause_ui():
                PWM.write_text('0\n')
                if not args.headless_only:
                    run_phase('headless_idle', args.samples)
                    run_phase('headless_imu_only', args.samples, sensor=sensor)
                    run_phase('headless_imu_uart', args.samples, fd, sensor)
                run_phase('headless_full', args.full_samples, fd, sensor, policy)
            completed = True
    finally:
        final_backlight = '0' if completed and args.keep_backlight_off else original_backlight
        PWM.write_text(final_backlight + '\n')
        emit(event='backlight_final', enabled=PWM.read_text().strip())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('onnx', type=Path)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--samples', type=int, default=300)
    parser.add_argument('--full-samples', type=int, default=1200)
    parser.add_argument('--keep-backlight-off', action='store_true')
    parser.add_argument('--headless-only', action='store_true', help='Run only the IMU, UART and velstand loop with the UI paused')
    main(parser.parse_args())

