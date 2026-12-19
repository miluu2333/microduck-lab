"""Dry-run PC endpoint for MicroDuck telemetry, speech and visual intent."""
import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import wave

import numpy as np
from pathlib import Path
import struct
import sys
import time
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from protocol import decode_device_frame


def log(**data):
    print(json.dumps(data), flush=True)


def intent(frame, wav, asr, model):
    start = time.perf_counter()
    with wave.open(io.BytesIO(wav), 'rb') as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
            raise ValueError('Expected 16 kHz mono PCM16 WAV')
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype='<i2').astype(np.float32) / 32768
    segments, _ = asr.transcribe(samples, language='en', beam_size=1)
    instruction = ' '.join(segment.text.strip() for segment in segments)
    after_asr = time.perf_counter()
    if not instruction:
        return {'seq': frame['seq'], 'target': 'absent', 'intent': 'stop', 'transcript': '',
                'asr_ms': (after_asr - start) * 1000, 'vlm_ms': 0}
    image = base64.b64encode(frame['jpeg']).decode('ascii')
    prompt = ('You are interpreting a camera image for a tabletop robot dry run. '
              f'Speech transcript: {instruction}\n'
              'Locate the block of the color requested in the speech transcript. Only consider that color. '
              'Select left, right, center or absent. Return JSON with only a target field. '
              'Use absent when the requested block is not visible.')
    obj = {'model': model, 'stream': False, 'format': 'json',
        'messages': [{'role': 'user', 'content': prompt, 'images': [image]}],
        'keep_alive': '15m', 'options': {'temperature': 0, 'num_ctx': 2048, 'num_predict': 48}}
    req = Request('http://127.0.0.1:11434/api/chat', data=json.dumps(obj).encode(),
                  headers={'Content-Type': 'application/json'})
    log(event='asr_done', seq=frame['seq'], transcript=instruction, ms=round((after_asr-start)*1000,2))
    with urlopen(req, timeout=22) as response:
        output = json.load(response)
    target = json.loads(output['message']['content'])['target']
    command = {'left': 'turn_left', 'right': 'turn_right', 'center': 'hold', 'absent': 'stop'}[target]
    return {'seq': frame['seq'], 'target': target, 'intent': command, 'transcript': instruction,
            'asr_ms': round((after_asr - start) * 1000, 2),
            'vlm_ms': round((time.perf_counter() - after_asr) * 1000, 2),
            'vlm_load_ms': round(output.get('load_duration', 0) / 1e6, 2), 'dry_run': True}


def load_asr(path):
    from faster_whisper import WhisperModel
    asr = WhisperModel(str(path), device='cpu', compute_type='int8', cpu_threads=2, local_files_only=True)
    return asr


def make_server(address, port, token, asr, model):
    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            status = 200
            try:
                if self.headers.get('X-Bench-Token') != token or self.path not in ('/echo', '/infer'):
                    self.send_error(403)
                    return
                size = int(self.headers['Content-Length'])
                if not 4 < size <= 600_000:
                    self.send_error(413)
                    return
                payload = self.rfile.read(size)
                frame_size, = struct.unpack_from('<I', payload)
                if not 155 < frame_size <= len(payload) - 4:
                    raise ValueError('invalid telemetry frame size')
                frame = decode_device_frame(payload[4:4+frame_size])
                if frame['n_j'] != 14 or not frame['jpeg'].startswith(b'\xff\xd8') or not frame['jpeg'].endswith(b'\xff\xd9'):
                    raise ValueError('invalid joint count or JPEG')
                if self.path == '/infer':
                    wav = payload[4+frame_size:]
                    result = intent(frame, wav, asr, model)
                    log(event='pc_inference', jpeg_bytes=len(frame['jpeg']), wav_bytes=len(wav), **result)
                else:
                    result = {'seq': frame['seq'], 'echo': True}
            except Exception as exc:
                status = 500
                result = {'error': str(exc)}
                log(event='pc_error', **result)
            body = json.dumps(result).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return ThreadingHTTPServer((address, port), Endpoint)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bind', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18765)
    parser.add_argument('--asr', type=Path, required=True)
    parser.add_argument('--model', default='qwen2.5vl:7b')
    args = parser.parse_args()
    with make_server(args.bind, args.port, os.environ['MICRODUCK_BENCH_TOKEN'], load_asr(args.asr), args.model) as server:
        log(event='listening', bind=args.bind, port=args.port)
        server.serve_forever()
