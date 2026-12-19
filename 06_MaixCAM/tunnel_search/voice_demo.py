"""Offline WAV -> Mandarin transcript -> whitelisted simulation task."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter
from contracts import parse_command
from demo import run
from sim_field import SCENARIOS


def decode_wav(path, max_seconds=12):
    import av
    import numpy as np

    resampler = av.AudioResampler(format='s16', layout='mono', rate=16000)
    audio = []
    count = 0
    with av.open(str(path), mode='r') as container:
        for frame in container.decode(audio=0):
            for pcm in resampler.resample(frame):
                count += pcm.samples
                if count > 16000 * max_seconds:
                    raise ValueError('recording exceeds time limit')
                audio.append(pcm.to_ndarray().reshape(-1))
        audio.extend(pcm.to_ndarray().reshape(-1) for pcm in resampler.resample(None))
    if not audio:
        raise ValueError('empty audio')
    return np.concatenate(audio).astype('float32') / 32768.


def evaluate(model_path, prompts, scenario, out):
    from faster_whisper import WhisperModel

    model = WhisperModel(str(model_path.resolve(strict=True)), device='cpu',
                         compute_type='int8', cpu_threads=4, local_files_only=True)
    results = []
    for wav in prompts:
        start = perf_counter()
        pcm = decode_wav(wav)
        transcript = ''
        if abs(pcm).max() >= .008:
            segments, _ = model.transcribe(pcm, language='zh', beam_size=3,
                                           condition_on_previous_text=False, temperature=0)
            transcript = ''.join(seg.text for seg in segments).strip()
        item = dict(file=wav.name, transcript=transcript, asr_s=round(perf_counter()-start, 3))
        try:
            task = parse_command(transcript)
        except ValueError:
            item['status'] = 'rejected'
        else:
            result = run(scenario, transcript, out / wav.stem)
            item.update(task=task, status=result['status'], steps=result['steps'])
        results.append(item)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'speech.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf8')
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('wav', nargs='+', type=Path)
    cli.add_argument('--model', required=True, type=Path)
    cli.add_argument('--scenario', choices=SCENARIOS, default='target')
    args = cli.parse_args()
    if len({file.stem for file in args.wav}) != len(args.wav):
        cli.error('WAV names must be distinct')
    out = Path('output') / ('speech-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    results = evaluate(args.model, args.wav, args.scenario, out)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(out)
