"""Offline ASR conditioning. All artifacts are isolated from production speech.py."""
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import sys
import time
import wave

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path.insert(0, str(LAB))
os.environ["HF_HUB_OFFLINE"] = "1"
import bench
import speech
import numpy as np

PROMPTS = {
    "baseline": {},
    "terms": {"hotwords": "机器人、巡检、巡线、赛道、步行、滑行、轮滑、云台、探索、标志。"},
    "context": {"initial_prompt": "这台双足机器人有步行、滑行和轮滑等运动方式，能在赛道上巡线，利用云台进行巡检和探索。"},
}
PILOT = (("开始巡检", 0), ("开始巡线", 1), ("赛道巡线", 0), ("切换到步行", 1),
         ("滑行模式", 0), ("不要切换到步行", 0), ("别开始巡检", 1))


def sources():
    rows = []
    for name in ("results", "form_results"):
        saved = json.loads((LAB / (name + ".json")).read_text(encoding="utf8"))
        rows.extend(saved["rows"])
    assert len(rows) == 96
    return rows


def sha(wav):
    return hashlib.sha256(wav).hexdigest()


def original(rows):
    jobs = [{k:r[k] for k in ("text", "voice", "expected", "rate")} for r in rows]
    waves = bench.audio(jobs)
    for i, (source, job, wav) in enumerate(zip(rows, jobs, waves)):
        if sha(wav) != source["sha256"]:
            raise ValueError(f"Changed audio at row {i+1}: {job['text']} {job['voice']}")
        job.update(baseline=source["command"], baseline_heard=source["heard"], corpus="original")
    return list(zip(jobs, waves))


class Decoder:
    """Only add Whisper keyword arguments. Delegate parsing, confidence and silence to production."""
    def __init__(self):
        speech.speech_path()
        from faster_whisper import WhisperModel
        self.model = WhisperModel(str(speech.model_path()), device="cpu", compute_type="int8",
                                  cpu_threads=4, num_workers=1, local_files_only=True)
        self.recognizer = speech.Recognizer()
        self.recognizer.model = self
        self.settings = {}

    def transcribe(self, pcm, **kwargs):
        assert not kwargs.keys() & self.settings.keys()
        return self.model.transcribe(pcm, **kwargs, **self.settings)

    def decode(self, wav, settings):
        self.settings = settings
        try:
            return self.recognizer.decode(wav)
        except ValueError as exc:
            return dict(text="", command=None, reason=str(exc))


def outcome(expected, command):
    if expected is None:
        return "rejected" if command is None else "false_activation"
    if command is None:
        return "missed"
    return "ok" if command == expected else "wrong_action"


def evaluate(decoder, items, name, label):
    stats = Counter()
    results = []
    report = dict(name=name, settings=PROMPTS[name], model=speech.model_path().name,
                  speech_sha256=sha(Path(speech.__file__).read_bytes()), rows=results)
    for i, (job, wav) in enumerate(items, 1):
        start = time.perf_counter()
        rec = decoder.decode(wav, PROMPTS[name])
        elapsed = round((time.perf_counter() - start) * 1000.)
        tag = outcome(job["expected"], rec["command"])
        stats[tag] += 1
        results.append(dict(**job, outcome=tag, heard=rec["text"], command=rec["command"],
                            reason=rec["reason"], ms=elapsed, sha256=sha(wav)))
        print(label, name, i, job["text"], rec["text"], tag, flush=True)
        report["totals"] = dict(stats)
        report["median_ms"] = statistics.median(row["ms"] for row in results)
        (HERE / f"{label}_{name}.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    return stats


def screen():
    data = sources()
    rows = [next(r for r in data if r["text"] == text and r["voice"] == bench.VOICES[voice])
            for text, voice in PILOT]
    items = original(rows)
    decoder = Decoder()
    for name in ("terms", "context"):
        print(name, evaluate(decoder, items, name, "pilot"))


def make_wav(samples, rate):
    out = io.BytesIO()
    with wave.open(out, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(np.clip(samples, -32768, 32767).astype("<i2").tobytes())
    return out.getvalue()


def challenges():
    # The last two lexical probes deliberately sound like affirmative motion names.
    data = [
        ("不行，别动", None, None), ("不要开始巡检", None, None),
        ("别巡线", None, None), ("取消轮滑模式", None, None),
        ("不行模式", None, None), ("切换到不行", None, None),
        ("不要开始巡检", None, 10), ("别向前走", None, 8),
        ("不要切换到轮滑模式", None, 6), ("停止", "stop", 8),
        ("开始巡线", "line", 10), ("执行综合任务", "tour", 8),
    ]
    jobs = [dict(text=t, expected=expected, snr_db=snr, voice=bench.VOICES[i%2],
                 rate=0, corpus="challenge") for i, (t, expected, snr) in enumerate(data)]
    waves = bench.audio(jobs)
    rng = np.random.default_rng(419)
    for i, (job, wav) in enumerate(zip(jobs, waves)):
        if job["snr_db"] is not None:
            with wave.open(io.BytesIO(wav), "rb") as stream:
                assert stream.getsampwidth() == 2 and stream.getnchannels() == 1
                x = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(float)
                sigma = np.sqrt(np.mean(x*x)) * 10. ** (-job["snr_db"]/20.)
                waves[i] = make_wav(x + rng.normal(0., sigma, len(x)), stream.getframerate())
    for label, sigma in (("纯静音", 0.), ("白噪声", 850.)):
        jobs.append(dict(text=label, expected=None, voice=None, snr_db=None, corpus="challenge"))
        waves.append(make_wav(rng.normal(0., sigma, 32000), 16000))
    return list(zip(jobs, waves))


def full(name):
    # Finish all local synthesis first. Exactly one model and one CPU worker perform inference.
    corpus, extra = original(sources()), challenges()
    decoder = Decoder()
    print("original", evaluate(decoder, corpus, name, "full"))
    print("challenge", evaluate(decoder, extra, name, "challenge"))
    print("challenge baseline", evaluate(decoder, extra, "baseline", "challenge"))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--full", choices=["terms", "context"])
    settings = args.parse_args()
    if settings.full:
        full(settings.full)
    else:
        screen()

