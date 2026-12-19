"""Direct Wi-Fi MJPEG benchmark with the local MicroDuck control loop."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import socket
import threading
import time
from urllib.parse import parse_qs, urlsplit

from maixcam_minimal import emit, exchange, pause_ui, serial_loopback
from maixcam_multimodal import BoardBench


class WebStream(ThreadingHTTPServer):
    def __init__(self, address, token, bench):
        super().__init__(address, StreamRequest)
        self.token = token
        self.bench = bench
        self.requests = queue.Queue(maxsize=1)

    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(5)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return sock, addr


class StreamRequest(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'

    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.headers.get('X-Bench-Token') != self.server.token:
            self.send_error(403)
            return
        url = urlsplit(self.path)
        if url.path == '/audio.wav':
            self.reply_data('audio/wav', self.server.bench.speech)
            return
        if url.path == '/state.json':
            snapshot = self.server.bench.latest
            if snapshot is None:
                self.send_error(503)
                return
            ns, q, dq, gyro, quat = snapshot
            self.reply_data('application/json', json.dumps({'time_ms': ns // 1_000_000,
                'q': q, 'dq': dq, 'gyro': gyro, 'quat': quat}).encode())
            return
        if url.path != '/video.mjpg':
            self.send_error(404)
            return
        try:
            hz = int(parse_qs(url.query)['hz'][0])
            if hz not in (1, 5):
                raise ValueError()
        except (ValueError, KeyError):
            self.send_error(400)
            return
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.end_headers()
        start, stop = threading.Event(), threading.Event()
        self.server.requests.put((hz, start, stop), timeout=3)
        if not start.wait(timeout=30):
            return
        images = tuple(self.server.bench.image_sets[320].values())
        begin = time.monotonic()
        count = 0
        try:
            while not stop.is_set():
                jpeg = images[count % len(images)]
                headers = f'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\nX-Sequence: {count}\r\n\r\n'
                self.wfile.write(headers.encode() + jpeg + b'\r\n')
                count += 1
                sleep = begin + count / hz - time.monotonic()
                if sleep > 0:
                    stop.wait(sleep)
        except OSError as error:
            emit(event='stream_error', message=str(error))
        finally:
            emit(event='board_stream', hz=hz, sent=count)

    def do_POST(self):
        if self.headers.get('X-Bench-Token') != self.server.token:
            self.send_error(403)
            return
        if self.path != '/intent':
            self.send_error(404)
            return
        try:
            size = int(self.headers['Content-Length'])
            if not 0 < size <= 256:
                raise ValueError('invalid length')
            intent = json.loads(self.rfile.read(size))
            if (type(intent['seq']) is not int or intent['seq'] < 0 or
                    intent['intent'] not in ('turn_left', 'turn_right', 'stop')):
                raise ValueError('invalid intent')
        except (TypeError, ValueError, KeyError):
            self.send_error(400)
            return
        result = {'seq': intent['seq'], 'intent': intent['intent'], 'dry_run': True}
        emit(event='board_intent_received', **result)
        self.reply_data('application/json', json.dumps(result).encode())

    def reply_data(self, mime, body):
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main(root, address, native_library=None):
    token = os.environ['MICRODUCK_BENCH_TOKEN']
    bench = BoardBench(root, '', token, 320)
    if native_library is None:
        cases = [(1, 'numpy', bench.policy), (5, 'numpy', bench.policy)]
    else:
        from maixcam_native_bench import NativeVelstand, load_fixtures, validate_native
        native = NativeVelstand(native_library, bench.policy)
        obs, actions = load_fixtures(root / 'velstand.npz')
        validate_native(native, obs, actions, native_library)
        cases = [(5, 'numpy', bench.policy), (5, 'native', native)]
    with serial_loopback() as fd, pause_ui(), WebStream((address, 0), token, bench) as server:
        if not exchange(fd, bytes(range(256))):
            raise RuntimeError('Connect the UART1 loopback jumper before testing')
        threading.Thread(target=server.serve_forever, daemon=True).start()
        emit(event='web_ready', port=server.server_address[1])
        try:
            bench.run(fd, 'idle', 500)
            for expected_hz, backend, policy in cases:
                hz, start, stop = server.requests.get(timeout=25)
                try:
                    if native_library is not None and hz != expected_hz:
                        raise ValueError('The native comparison uses 5 Hz MJPEG for both phases')
                    bench.policy = policy
                    start.set()
                    emit(event='web_phase', hz=hz, backend=backend)
                    bench.run(fd, 'idle', 1000)
                finally:
                    stop.set()
        finally:
            server.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bind', required=True)
    parser.add_argument('--root', type=Path, default=Path(__file__).parent)
    parser.add_argument('--compare-native', type=Path, metavar='LIBRARY',
                        help='Compare NumPy and the native policy with successive 5 Hz streams')
    args = parser.parse_args()
    main(args.root, args.bind, args.compare_native)
