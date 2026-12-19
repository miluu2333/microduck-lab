"""PC intent -> board C++ policy -> simulated servo frames over UART loopback."""
import argparse
from contextlib import contextmanager, nullcontext
import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import select
import signal
import struct
import termios
import threading
import time

import numpy as np

from maixcam_minimal import (
    PWM, UART, Velstand, emit, imu, pause_ui, qmi8658, serial_loopback, stats, stop_process, valid_imu,
)
from maixcam_native_bench import NativeVelstand, load_fixtures, validate_native

HEADER = bytes.fromhex('ff ff fd 00')
IDS = (11, 12, 13, 14, 15, 21, 22, 23, 24, 25, 31, 32, 33, 34)
HD1910_IDS = (20, 21, 22, 23, 24, 30, 31, 32, 33, 10, 11, 12, 13, 14)
HD1910_FEEDBACK_ADDR, HD1910_FEEDBACK_WIDTH = 56, 4
HD1910_GOAL_ADDR, HD1910_GOAL_WIDTH = 42, 6
READ_ADDR, READ_LEN = 128, 8
MASK = bytes(i ^ 0xa5 for i in range(256))
UNSTUFFED_ESCAPE = b'\xff\xff\xfd'


def crc16(data):
    crc = 0
    for octet in data:
        crc = (crc << 8 & 65535) ^ CRC_TABLE[(crc >> 8) ^ octet]
    return crc


def crc_entry(octet):
    crc = octet << 8
    for _ in range(8):
        crc = ((crc << 1) ^ (0x8005 if crc & 0x8000 else 0)) & 65535
    return crc


CRC_TABLE = tuple(crc_entry(i) for i in range(256))


def packet(device, inst, payload, calculate_crc=crc16):
    body = (bytes([inst]) + payload).replace(UNSTUFFED_ESCAPE, UNSTUFFED_ESCAPE + b'\xfd')
    prefix = HEADER + struct.pack('<BH', device, len(body) + 2) + body
    return prefix + struct.pack('<H', calculate_crc(prefix))


def fixture(fast):
    req = packet(0xfe, 0x8a if fast else 0x82, struct.pack('<HH', READ_ADDR, READ_LEN) + bytes(IDS))
    data = {device: struct.pack('<ii', i - 6, 2048 + i) for i, device in enumerate(IDS)}
    if fast:
        reply = bytearray(HEADER + struct.pack('<BHB', 0xfe, 1 + len(IDS) * 12, 0x55))
        for device in IDS:
            reply.extend(bytes([0, device]) + data[device])
            reply.extend(struct.pack('<H', crc16(reply)))
        return req, bytes(reply)
    return req, b''.join(packet(device, 0x55, b'\0' + data[device]) for device in IDS)


def decode_feedback(reply, fast, ids=IDS, width=READ_LEN, calculate_crc=crc16):
    readings = {}
    if fast:
        expected = HEADER + struct.pack('<BHB', 0xfe, 1 + len(ids) * (width + 4), 0x55)
        if (reply[:8] != expected or len(reply) != 8 + len(ids) * (width + 4) or
                calculate_crc(reply[:-2]) != int.from_bytes(reply[-2:], 'little')):
            raise ValueError('invalid combined status length, header or CRC')
        for offset, device in enumerate(ids):
            start = 8 + offset * (width + 4)
            if reply[start:start + 2] != bytes([0, device]):
                raise ValueError('wrong ID or status error')
            readings[device] = reply[start + 2:start + 2 + width]
    else:
        cursor = 0
        for device in ids:
            size = int.from_bytes(reply[cursor + 5:cursor + 7], 'little') + 7
            frame = reply[cursor:cursor + size]
            if (frame[:5] != HEADER + bytes([device]) or len(frame) != size or
                    calculate_crc(frame[:-2]) != int.from_bytes(frame[-2:], 'little')):
                raise ValueError('invalid individual status frame')
            body = frame[7:-2].replace(UNSTUFFED_ESCAPE + b'\xfd', UNSTUFFED_ESCAPE)
            if body[:2] != b'\x55\x00' or len(body) != width + 2:
                raise ValueError('wrong data length or status error')
            readings[device] = body[2:]
            cursor += size
        if cursor != len(reply):
            raise ValueError('unexpected trailing bytes')
    return readings


def protocol_test():
    # ROBOTIS Protocol 2.0 example with IDs 3, 7 and 4.
    example = bytes.fromhex('ff ff fd 00 fe 19 00 55 00 03 a6 00 00 00 84 08 '
                            '00 07 1f 08 00 00 16 ca 00 04 ff 03 00 00 d1 9e')
    decoded = decode_feedback(example, True, (3, 7, 4), 4)
    assert [int.from_bytes(value, 'little') for value in decoded.values()] == [166, 2079, 1023]
    for fast in (False, True):
        _, frame = fixture(fast)
        assert len(decode_feedback(frame, fast)) == len(IDS)
        for bad in (frame[:-1], frame[:-1] + bytes([frame[-1] ^ 1])):
            try:
                decode_feedback(bad, fast)
            except ValueError:
                continue
            raise AssertionError('malformed feedback accepted')
    emit(event='protocol_selftest', passed=True)


def feetech_packet(device, instruction_or_status, data):
    body = bytes((device, len(data) + 2, instruction_or_status)) + data
    return b'\xff\xff' + body + bytes((~sum(body) & 0xff,))


def feetech_read_request(ids, width=HD1910_FEEDBACK_WIDTH):
    return feetech_packet(0xfe, 0x82, bytes((HD1910_FEEDBACK_ADDR, width, *ids)))


def feetech_goals(ids, positions, *, speed=0):
    # FT5 puts position and speed at 42..47, leaving acceleration at 41 alone.
    blocks = b''.join(struct.pack('<BHHH', device, position, 0, speed)
                      for device, position in zip(ids, positions, strict=True))
    return feetech_packet(0xfe, 0x83, bytes((HD1910_GOAL_ADDR, HD1910_GOAL_WIDTH)) + blocks)


def feetech_feedback(reply, ids, width=HD1910_FEEDBACK_WIDTH):
    frame_length = width + 6
    if len(reply) != len(ids) * frame_length:
        raise ValueError('missing or extra Feetech status bytes')
    seen = {}
    for start in range(0, len(reply), frame_length):
        frame = reply[start:start + frame_length]
        device, length, status = frame[2:5]
        if (frame[:2] != b'\xff\xff' or length != width + 2 or
                frame[-1] != (~sum(frame[2:-1]) & 0xff)):
            raise ValueError('invalid Feetech status frame')
        if device not in ids or device in seen or status:
            raise ValueError(f'unexpected ID or error in Feetech status: {device}, {status}')
        seen[device] = frame[5:-1]
    return seen


def feetech_signed(value):
    return -(value & 0x7fff) if value & 0x8000 else value


def feetech_fixture():
    frames = []
    for index, device in enumerate(HD1910_IDS):
        velocity = index - 6
        signed_magnitude = abs(velocity) | (0x8000 if velocity < 0 else 0)
        data = struct.pack('<HH', 2048 + index, signed_magnitude)
        frames.append(feetech_packet(device, 0, data))
    return feetech_read_request(HD1910_IDS), b''.join(frames)


def feetech_protocol_test():
    # Independent vectors from FEETECH SCS protocol manual sections 4.6 and 4.7.
    assert feetech_read_request((1, 2), 8) == bytes.fromhex('ff ff fe 06 82 38 08 01 02 36')
    assert feetech_goals((1, 2, 3, 4), (2048,) * 4, speed=1000) == bytes.fromhex(
        'ff ff fe 20 83 2a 06 01 00 08 00 00 e8 03 02 00 08 00 00 e8 03 '
        '03 00 08 00 00 e8 03 04 00 08 00 00 e8 03 58')
    statuses = bytes.fromhex('ff ff 01 0a 00 00 08 00 00 00 00 79 1e 55 '
                             'ff ff 02 0a 00 ff 07 00 00 00 00 77 23 53')
    decoded = feetech_feedback(statuses, (1, 2), 8)
    assert [int.from_bytes(value[:2], 'little') for value in decoded.values()] == [2048, 2047]
    _, fixture_reply = feetech_fixture()
    fixture_data = feetech_feedback(fixture_reply, HD1910_IDS)
    assert feetech_signed(struct.unpack('<HH', fixture_data[HD1910_IDS[0]])[1]) == -6
    for invalid in (fixture_reply[:-1], fixture_reply[:-1] + bytes((fixture_reply[-1] ^ 1,)),
                    fixture_reply[:10] + fixture_reply[:-10]):
        try:
            feetech_feedback(invalid, HD1910_IDS)
        except ValueError:
            continue
        raise AssertionError('malformed Feetech feedback accepted')
    emit(event='protocol_selftest', profile='hd1910', passed=True)


def read_back(fd, data, *, encoded=False, sent_prefix=0, timeout=.010):
    """Exercise physical UART. Scramble goal frames to make them inert on a bus."""
    wire = data.translate(MASK) if encoded else data
    deadline = time.monotonic() + timeout
    cursor = sent_prefix
    received = bytearray()
    while len(received) < len(wire):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('UART loopback timed out')
        reads, writes, _ = select.select([fd], [fd] if cursor < len(wire) else (), (), remaining)
        if reads:
            try:
                received.extend(os.read(fd, 4096))
            except BlockingIOError:
                pass
        if writes:
            try:
                cursor += os.write(fd, wire[cursor:])
            except BlockingIOError:
                pass
    result = bytes(received).translate(MASK) if encoded else bytes(received)
    if result != data:
        raise ValueError('UART loopback data mismatch')
    return result


def feetech_read_back(fd, data):
    # There must be no valid Feetech header among the bytes actually sent.
    wire = data.translate(MASK)
    if b'\xff\xff' in wire or wire.startswith(b'\xff') or wire.endswith(b'\xff'):
        raise ValueError('unsafe Feetech loopback fixture')
    return read_back(fd, data, encoded=True)


def sample_observation(sensor, neutral):
    sample = sensor.read()
    if not valid_imu(sample) or math.hypot(*sample[:3]) < .1:
        raise ValueError('invalid IMU')
    norm = math.hypot(*sample[:3])
    neutral[:3] = [math.radians(x) for x in sample[3:6]]
    neutral[3:6] = [x / norm for x in sample[:3]]


def feetech_staged_feedback(fd, request, response, gap_us, read_imu):
    """Start fixture TX, acquire IMU while it shifts out, then collect the fixture reply."""
    request_wire = request.translate(MASK)
    complete = request + response
    complete_wire = complete.translate(MASK)
    if b'\xff\xff' in complete_wire or complete_wire.startswith(b'\xff') or complete_wire.endswith(b'\xff'):
        raise ValueError('unsafe Feetech loopback fixture')
    start = time.monotonic_ns()
    if os.write(fd, request_wire) != len(request_wire):
        raise OSError('short UART fixture request')
    earliest_reply_ns = time.monotonic_ns() + (len(request_wire) * 10 + gap_us) * 1000
    read_imu()
    imu_done = time.monotonic_ns()
    if imu_done < earliest_reply_ns:
        time.sleep((earliest_reply_ns - imu_done) / 1e9)
    reply = read_back(fd, complete, encoded=True, sent_prefix=len(request))
    return reply[len(request):], time.monotonic_ns() - start, imu_done - start


class LatestImu:
    """Single writer; publish one complete IMU snapshot, never a partial sample."""

    def __init__(self, sensor):
        self.sensor = sensor
        self.latest = None
        self.error = None
        self.stop = threading.Event()
        self.ready = threading.Event()

    def collect(self):
        period_ns = 4_000_000
        deadline_ns = time.monotonic_ns()
        try:
            while not self.stop.is_set():
                sample = self.sensor.read()
                if valid_imu(sample) and math.hypot(*sample[:3]) >= .1:
                    norm = math.hypot(*sample[:3])
                    values = [math.radians(x) for x in sample[3:6]]
                    values.extend(x / norm for x in sample[:3])
                    self.latest = (time.monotonic_ns(), values)
                    if not self.ready.is_set():
                        self.ready.set()
                deadline_ns += period_ns
                now_ns = time.monotonic_ns()
                if deadline_ns <= now_ns:
                    deadline_ns += ((now_ns - deadline_ns) // period_ns + 1) * period_ns
                if self.stop.wait((deadline_ns - now_ns) / 1e9):
                    break
        except Exception as exc:
            self.error = exc
            self.ready.set()

    def observation(self):
        snapshot = self.latest
        if self.error is not None:
            raise ValueError(f'IMU sampler failed: {self.error}')
        if snapshot is None or time.monotonic_ns() - snapshot[0] >= 20_000_000:
            raise ValueError('IMU sample missing or stale')
        return snapshot


@contextmanager
def sampled_imu(sensor):
    sampler = LatestImu(sensor)
    thread = threading.Thread(target=sampler.collect, daemon=True)
    thread.start()
    try:
        if not sampler.ready.wait(timeout=1):
            raise ValueError('IMU sampler startup timed out')
        sampler.observation()
        yield sampler
    finally:
        sampler.stop.set()
        thread.join(timeout=1)
        if thread.is_alive():
            raise RuntimeError('IMU sampler failed to stop')


@contextmanager
def uart_rx_trigger(trigger):
    if trigger is None:
        yield
        return
    tty = Path('/sys/class/tty') / Path(UART).name
    path = next((candidate for candidate in (tty / 'rx_trig_bytes', tty / 'device/rx_trig_bytes')
                 if candidate.is_file()), None)
    if path is None:
        raise OSError(f'{UART} has no configurable RX FIFO trigger')
    original = path.read_text()
    try:
        path.write_text(f'{trigger}\n')
        actual = int(path.read_text())
        if trigger != actual:
            raise ValueError(f'UART RX FIFO trigger readback {actual}, expected {trigger}')
        emit(event='uart_rx_trigger', before=int(original), selected=actual)
        yield
    finally:
        path.write_text(original)
        emit(event='uart_rx_trigger_restored', value=int(path.read_text()))


@contextmanager
def cpu_performance(enabled):
    if not enabled:
        yield
        return
    policy = Path('/sys/devices/system/cpu/cpufreq/policy0')
    governor = policy / 'scaling_governor'
    initial = governor.read_text().strip()
    if 'performance' not in (policy / 'scaling_available_governors').read_text().split():
        raise OSError('CPU frequency policy has no performance governor')
    try:
        governor.write_text('performance\n')
        actual = governor.read_text().strip()
        if actual != 'performance':
            raise ValueError(f'CPU frequency governor readback: {actual}')
        emit(event='cpu_governor', selected=actual, before=initial,
             khz=int((policy / 'scaling_cur_freq').read_text()))
        yield
    finally:
        governor.write_text(initial + '\n')
        emit(event='cpu_governor_restored', value=governor.read_text().strip())


class IntentServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address):
        super().__init__(address, Handler)
        self.token = os.environ['MICRODUCK_BENCH_TOKEN']
        self.lock = threading.Lock()
        self.command = (-1, 0.0, 0.0, -1)
        self.latest = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get('X-Bench-Token') != self.server.token:
            return self.reply(403, {})
        if self.path != '/state':
            return self.reply(404, {})
        with self.server.lock:
            latest = self.server.latest
        self.reply(200, latest or {})

    def do_POST(self):
        if self.headers.get('X-Bench-Token') != self.server.token:
            return self.reply(403, {})
        if self.path != '/intent':
            return self.reply(404, {})
        try:
            length = int(self.headers['Content-Length'])
            if not 0 < length <= 256:
                raise ValueError('invalid length')
            obj = json.loads(self.rfile.read(length))
            seq, direction = obj['seq'], obj['intent']
            if type(seq) is not int or not 0 <= seq <= 0x7fffffff:
                raise ValueError('invalid sequence')
            yaw = {'turn_left': .3, 'turn_right': -.3, 'stop': 0.0}[direction]
        except (KeyError, TypeError, ValueError, OverflowError):
            return self.reply(400, {})
        with self.server.lock:
            accepted = seq > self.server.command[0]
            if accepted:
                self.server.command = (seq, 0.0, yaw, time.monotonic_ns())
        self.reply(202 if accepted else 409, {'seq': seq, 'accepted': accepted})


def phase(fd, sensor, native, server, kind, hz, ticks, gap_us, *, sampler=None, staged=False, policy_hz=None):
    feetech = kind == 'hd1910'
    fast = kind == 'fast'
    ids = HD1910_IDS if feetech else IDS
    request, response = feetech_fixture() if feetech else fixture(fast)
    transfer = feetech_read_back if feetech else read_back
    neutral = np.zeros(61, dtype=np.float32)
    output = native.output
    targets = (ctypes.c_uint * 14)()
    step = native.library.velstand_loopback_step
    step.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float,
                     ctypes.c_longlong, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint))
    step.restype = ctypes.c_int
    crc = native.library.loopback_crc16
    crc.argtypes = (ctypes.c_char_p, ctypes.c_uint)
    crc.restype = ctypes.c_ushort
    def calculate_crc(data):
        return crc(data, len(data))
    if not feetech:
        for reference_bytes in (request, response, b'\xff\xff\xfd\x00\xbb'):
            if calculate_crc(reference_bytes) != crc16(reference_bytes):
                raise ValueError('native CRC mismatch')
    period = round(1e9 / hz)
    policy_hz = policy_hz or hz
    policy_stride = hz // policy_hz
    times = {part: [] for part in ('start_lateness', 'start_interval', 'imu', 'imu_age',
                                  'uart', 'native_step', 'work', 'full')}
    skipped = late = over_20ms = errors = policy_calls = 0
    goal_bytes = 0
    previous_start = None
    seq = -1
    age_ns = accepted_ns = -1
    live = 0
    def read_imu():
        sample_observation(sensor, neutral)
    started = time.monotonic_ns()
    for tick in range(ticks):
        slot = started + tick * period
        remaining_s = (slot - time.monotonic_ns()) / 1e9
        if remaining_s > 0:
            time.sleep(remaining_s)
        tick_start = time.monotonic_ns()
        if tick_start >= slot + period:
            skipped += 1
            continue
        times['start_lateness'].append(tick_start - slot)
        if previous_start is not None:
            times['start_interval'].append(tick_start - previous_start)
        previous_start = tick_start
        try:
            if staged:
                raw, uart_ns, imu_ns = feetech_staged_feedback(fd, request, response, gap_us, read_imu)
            else:
                if sampler is None:
                    read_imu()
                else:
                    sampled_ns, values = sampler.observation()
                    neutral[:6] = values
                    times['imu_age'].append(time.monotonic_ns() - sampled_ns)
                since = time.monotonic_ns()
                imu_ns = since - tick_start
                transfer(fd, request)
                time.sleep(gap_us / 1e6)
                raw = transfer(fd, response)
                uart_ns = time.monotonic_ns() - since
            times['imu'].append(imu_ns)
            feedback = (feetech_feedback(raw, ids) if feetech else
                        decode_feedback(raw, fast, calculate_crc=calculate_crc))
            for joint, device in enumerate(ids):
                if feetech:
                    position, velocity = map(feetech_signed, struct.unpack('<HH', feedback[device]))
                    # Simulated FT5 velocity scale: one encoder step per second per count.
                    radians_per_second = velocity * math.tau / 4096
                else:
                    velocity, position = struct.unpack('<ii', feedback[device])
                    radians_per_second = velocity * .229 * math.tau / 60
                neutral[6 + joint] = (position - 2048) * math.tau / 4096
                neutral[20 + joint] = radians_per_second
            if policy_calls == 0 or tick % policy_stride == 0:
                with server.lock:
                    seq, vx, yaw, accepted_ns = server.command
                before = time.monotonic_ns()
                age_ns = before - accepted_ns if accepted_ns >= 0 else -1
                live = step(neutral.ctypes.data, native.params_address, vx, yaw, age_ns,
                            native.output_address, targets)
                if live < 0:
                    raise ValueError('invalid policy output')
                times['native_step'].append(time.monotonic_ns() - before)
                policy_calls += 1
            goal = (feetech_goals(ids, targets) if feetech else
                    packet(0xfe, 0x83, struct.pack('<HH', 116, 4) +
                           b''.join(struct.pack('<BI', i, v) for i, v in zip(ids, targets)),
                           calculate_crc=calculate_crc))
            goal_bytes = len(goal)
            since = time.monotonic_ns()
            if feetech:
                feetech_read_back(fd, goal)
            else:
                read_back(fd, goal, encoded=True)
            uart_ns += time.monotonic_ns() - since
            with server.lock:
                server.latest = {'seq': seq, 'tick': tick, 'fresh': bool(live),
                                 'yaw_used': round(float(neutral[50]), 3),
                                 'command_age_ms': age_ns / 1e6,
                                 'actions': output.tolist(), 'goal_counts': list(targets),
                                 'phase': kind, 'hz': hz}
            times['uart'].append(uart_ns)
        except (ValueError, TimeoutError, OSError) as exc:
            errors += 1
            termios.tcflush(fd, termios.TCIOFLUSH)
            if errors == 1:
                emit(event='tick_error', phase=kind, hz=hz, error=str(exc))
        done = time.monotonic_ns()
        elapsed = done - slot
        times['full'].append(elapsed)
        times['work'].append(done - tick_start)
        late += elapsed > period
        over_20ms += elapsed >= 20_000_000
    emit(event='loopback_result', phase=kind, hz=hz, ticks=ticks, gap_us=gap_us, late=late, skipped=skipped,
         errors=errors, over_20ms=over_20ms, policy_hz=policy_hz, policy_calls=policy_calls,
         async_imu=sampler is not None, staged=staged, request_bytes=len(request), reply_bytes=len(response),
         goal_bytes=goal_bytes, ms={part: stats(samples) for part, samples in times.items() if samples})
    return errors


def main(args):
    if args.hd1910 or args.hd1910_rt:
        feetech_protocol_test()
    else:
        protocol_test()
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop_process)
    root = args.root
    library = root / 'libvelstand.so'
    npz = root / 'velstand.npz'
    ref = Velstand(npz, root / 'velstand.onnx')
    native = NativeVelstand(library, ref)
    validate_native(native, *load_fixtures(npz), library)
    sensor = qmi8658.QMI8658(acc_odr=imu.AccOdr.ACC_ODR_250,
                             gyro_odr=imu.GyroOdr.GYRO_ODR_250,
                             gyro_scale=imu.GyroScale.GYRO_SCALE_250DPS, block=True)
    time.sleep(.4)
    errors = 0
    original_pwm = PWM.read_text().strip()
    try:
        with pause_ui(), cpu_performance(args.cpu_performance), serial_loopback() as fd, \
                uart_rx_trigger(args.rx_trigger), IntentServer((args.bind, 0)) as server:
            PWM.write_text('0\n')
            read_back(fd, b'UART1 dry-run echo check', timeout=.120)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                cases = (
                    ('normal', 50, 1000), ('fast', 50, 1000), ('fast', 75, 1000),
                    ('fast', 100, 1000), ('fast', 100, 250),
                )
                if args.hd1910_rt:
                    cases = (('hd1910', 100, args.gap_us),)
                elif args.hd1910:
                    cases = tuple(('hd1910', hz, 1000) for hz in (50, 75, 100))
                elif args.fast_only:
                    cases = (('fast', 50, 1000),)
                with (sampled_imu(sensor) if args.hd1910_rt and args.async_imu else nullcontext()) as sampler:
                    emit(event='loopback_ready', port=server.server_port)
                    for mode, hz, gap_us in cases:
                        errors += phase(fd, sensor, native, server, mode, hz, args.ticks, gap_us,
                                        sampler=sampler, staged=args.hd1910_rt and sampler is None,
                                        policy_hz=args.policy_hz if args.hd1910_rt else None)
            finally:
                server.shutdown()
    finally:
        PWM.write_text(original_pwm + '\n')
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--bind', required=True)
    parser.add_argument('--ticks', type=int, default=750)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--fast-only', action='store_true', help='Run only the 50 Hz DYNAMIXEL Fast Sync Read phase')
    mode.add_argument('--hd1910', action='store_true', help='Use simulated FEETECH HD1910M frames')
    mode.add_argument('--hd1910-rt', action='store_true', help='Run 100 Hz FEETECH with overlapped UART and IMU')
    parser.add_argument('--async-imu', action='store_true', help='Use a separate 250 Hz sampler for comparison')
    parser.add_argument('--gap-us', type=int, default=1000, help='Simulated reply turnaround for --hd1910-rt')
    parser.add_argument('--policy-hz', type=int, choices=(50, 100), default=100, help='Inference cadence for --hd1910-rt')
    parser.add_argument('--rx-trigger', type=int, choices=(1, 8), help='Temporarily adjust the UART RX FIFO threshold')
    parser.add_argument('--cpu-performance', action='store_true', help='Temporarily select the performance CPU governor')
    args = parser.parse_args()
    if args.ticks <= 0 or args.gap_us < 0 or (args.async_imu and not args.hd1910_rt):
        parser.error('ticks must be positive, gap-us nonnegative, and async-imu requires hd1910-rt')
    main(args)
