"""MaixCAM IMU, UART and ONNX loop during simulated media upload."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import struct
import threading
import time
from urllib.request import Request, urlopen

import numpy as np
from maix.ext_dev import imu, qmi8658
from maixcam_minimal import PERIOD_NS, Velstand, emit, exchange, pause_ui, serial_loopback, stats, valid_imu
from protocol import STAND_POSE, encode_device_frame


class BoardBench:
    def __init__(self, root, url, token, width):
        self.root, self.url, self.token = root, url, token
        self.latest = None
        self.sequence = 0
        self.policy = Velstand(root / 'velstand.npz', root / 'velstand.onnx')
        self.sensor = qmi8658.QMI8658(acc_odr=imu.AccOdr.ACC_ODR_250, gyro_odr=imu.GyroOdr.GYRO_ODR_250,
                                     gyro_scale=imu.GyroScale.GYRO_SCALE_250DPS, block=True)
        warmup_end = time.monotonic() + 3
        while time.monotonic() < warmup_end:
            sample = self.sensor.read()
            if valid_imu(sample) and .5 < math.hypot(*sample[:3]) < 1.5:
                break
            time.sleep(.02)
        else:
            raise RuntimeError('No valid QMI8658 sample')
        self.image_sets = {w: {name: (root / f'{name}{w}.jpg').read_bytes()
                               for name in ('left', 'right', 'absent')} for w in (640, 320, 160)}
        self.width = width
        self.speech = (root / 'goal.wav').read_bytes()

    def send(self, endpoint, image, audio=b'', timeout=4):
        self.sequence += 1
        imu_ns, joint, speed, gyro, quaternion = self.latest
        frame = encode_device_frame(self.sequence, imu_ns // 1_000_000, joint, speed, gyro, quaternion, image)
        payload = struct.pack('<I', len(frame)) + frame + audio
        request = Request(self.url + endpoint, data=payload, headers={'X-Bench-Token': self.token})
        start = time.monotonic_ns()
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
        elapsed = time.monotonic_ns() - start
        if result['seq'] != self.sequence:
            raise ValueError('Sequence mismatch')
        return elapsed, result, len(payload)

    def media(self, mode, ready, stop, finished, upload_hz):
        ready.wait()
        images = self.image_sets[self.width]
        try:
            if mode == 'infer':
                probes = [(name, jpeg, self.speech) for name, jpeg in images.items()]
                probes.append(('right', images['left'], (self.root / 'blue.wav').read_bytes()))
                for expected, jpeg, speech in probes:
                    elapsed, reply, payload_size = self.send('/infer', jpeg, speech, 29)
                    emit(event='board_inference', width=self.width, expected=expected, bytes=payload_size,
                         rtt_ms=round(elapsed / 1e6, 2), **reply)
                return
            elapsed_frames = []
            sent_bytes = errors = 0
            started = time.monotonic()
            while not stop.is_set():
                try:
                    elapsed, _, payload_size = self.send('/echo', images['left'])
                    elapsed_frames.append(elapsed)
                    sent_bytes += payload_size
                except Exception as exc:
                    errors += 1
                    if errors < 4:
                        emit(event='upload_error', error=str(exc))
                stop.wait(max(0, started + (len(elapsed_frames) + errors) / upload_hz - time.monotonic()))
            emit(event='upload_summary', width=self.width, requested_hz=upload_hz, jpeg_bytes=len(images['left']), frames=len(elapsed_frames), errors=errors, bytes=sent_bytes,
                 duration_s=round(time.monotonic() - started, 2), rtt_ms=stats(elapsed_frames))
        except Exception as exc:
            emit(event='media_error', mode=mode, error=str(exc))
        finally:
            finished.set()

    def run(self, fd, mode, max_ticks, upload_hz=5):
        tick_times = []
        late = skipped = uart_fail = sensor_fail = output_fail = 0
        rng = random.Random(50)
        request, feedback = rng.randbytes(30), rng.randbytes(264)
        command = bytearray(rng.randbytes(89))
        ready, stop, done = (threading.Event() for _ in range(3))
        worker = None
        if mode != 'idle':
            worker = threading.Thread(target=self.media, args=(mode, ready, stop, done, upload_hz), daemon=True)
            worker.start()
        obs = np.zeros(61, dtype=np.float32)
        obs[5] = -1
        last_slot = -1
        try:
            start = time.monotonic_ns()
            for number in range(max_ticks):
                last_slot = number
                slot = start + number * PERIOD_NS
                until = slot - time.monotonic_ns()
                if until > 0:
                    time.sleep(until / 1e9)
                if time.monotonic_ns() >= slot + PERIOD_NS:
                    skipped += 1
                    continue
                sample = self.sensor.read()
                sample_ns = time.monotonic_ns()
                acc_norm = math.hypot(*sample[:3]) if valid_imu(sample) else 0
                if acc_norm > 1e-6:
                    gyro = tuple(math.radians(x) for x in sample[3:6])
                    obs[:3] = gyro
                    obs[3:6] = tuple(x / acc_norm for x in sample[:3])
                    roll = math.atan2(-sample[1], -sample[2])
                    pitch = math.atan2(sample[0], math.hypot(*sample[1:3]))
                    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
                    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
                    self.latest = (sample_ns, STAND_POSE, (0.,) * 14, gyro, (cr*cp, sr*cp, cr*sp, -sr*sp))
                    ready.set()
                else:
                    sensor_fail += 1
                uart_fail += not exchange(fd, request)
                time.sleep(.001)
                uart_fail += not exchange(fd, feedback)
                action = self.policy(obs)
                if np.isfinite(action).all():
                    obs[34:48] = action
                    struct.pack_into('<14f', command, 0, *action)
                else:
                    output_fail += 1
                uart_fail += not exchange(fd, command)
                elapsed = time.monotonic_ns() - slot
                tick_times.append(elapsed)
                late += elapsed > PERIOD_NS
                if mode == 'infer' and done.is_set():
                    break
        finally:
            stop.set()
            ready.set()
            if worker:
                worker.join(timeout=5)
        emit(event='board_control', mode=mode, width=self.width, scheduled=last_slot+1, late=late, skipped=skipped,
             uart_errors=uart_fail, imu_errors=sensor_fail, model_errors=output_fail, tick_ms=stats(tick_times))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('url')
    cli.add_argument('--root', type=Path, default=Path(__file__).parent)
    cli.add_argument('--infer-width', type=int, choices=(320, 160), default=320)
    cli.add_argument('--low-rate-only', action='store_true')
    args = cli.parse_args()
    tester = BoardBench(args.root, args.url, os.environ['MICRODUCK_BENCH_TOKEN'], args.infer_width)
    with serial_loopback() as fd, pause_ui():
        if not exchange(fd, bytes(range(256))):
            raise RuntimeError('Connect the UART1 loopback jumper before testing')
        if args.low_rate_only:
            tester.run(fd, 'echo', 1200, upload_hz=1)
            raise SystemExit(0)
        tester.run(fd, 'idle', 500)
        for width in (640, 320, 160):
            tester.width = width
            tester.run(fd, 'echo', 500)
        tester.width = args.infer_width
        tester.run(fd, 'infer', 9000)
