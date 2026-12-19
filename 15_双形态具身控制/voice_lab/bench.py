"""Local-only exercise of the real recognizer using synthetic speech in memory."""
from collections import Counter
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import wave

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ["HF_HUB_OFFLINE"] = "1"
import speech

VOICES = ("Microsoft Huihui Desktop", "Microsoft Kangkang")
POSITIVE = {
    "tour": ("执行综合任务", "开始巡检", "开始综合任务"),
    "stop": ("停止", "停下", "停车"),
    "forward": ("向前走", "向前移动"), "left": ("左转", "向左转"),
    "explore": ("开始探索", "开始自主探索"), "mission": ("寻找红色标志", "找红色标志"),
    "line": ("开始巡线", "沿线行驶", "赛道巡线"),
    "look": ("打开云台", "开启云台", "跟踪红色标志"),
    "walk": ("切换到步行", "步行模式"), "roll": ("切换到滑行", "滑行模式"),
}
NEGATIVE = ("不要执行综合任务", "别开始巡检", "取消综合任务", "不要向前走", "别向前走", "不向前走",
            "不要左转", "别左转", "禁止左转", "不要开始探索", "不要寻找红色标志", "不要开始巡线",
            "别打开云台", "不要切换到步行", "不要切换到滑行", "不执行综合任务", "不要停止")


def audio(jobs):
    proc = subprocess.run(["pwsh", "-NoLogo", "-NoProfile", "-NonInteractive", "-File",
                           str(HERE / "synthesize.ps1")], capture_output=True,
                          input=json.dumps(jobs).encode("utf8"), timeout=90)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode("utf8", "replace")[:500])
    lines = proc.stdout.splitlines()
    if len(lines) != len(jobs):
        raise RuntimeError("Missing TTS output")
    return [base64.b64decode(line, validate=True) for line in lines]


def test_jobs():
    tests = [(word, action) for action, words in POSITIVE.items() for word in words]
    tests.extend((text, None) for text in NEGATIVE)
    return [dict(voice=voice, rate=0, text=word, expected=action)
            for word, action in tests for voice in VOICES]


def run(jobs, path, save_examples=False):
    utterances = audio(jobs)
    if len({hashlib.sha256(x).digest() for x in utterances}) != len(jobs):
        raise RuntimeError("Duplicate synthesized audio")
    recognizer = speech.Recognizer()
    stats = Counter()
    rows = []
    saved = {}
    for job, wav in zip(jobs, utterances):
        start = time.monotonic()
        try:
            result = recognizer.decode(wav)
        except ValueError as exc:
            result = dict(text="", command=None, reason=str(exc))
        elapsed = round((time.monotonic() - start) * 1000)
        with wave.open(io.BytesIO(wav), "rb") as w:
            seconds = round(w.getnframes() / w.getframerate(), 3)
        command = result["command"]
        if job["expected"] is None:
            category = "rejected" if command is None else "false_activation"
        elif not command:
            category = "missed"
        else:
            category = "ok" if command == job["expected"] else "wrong_action"
        stats[category] += 1
        row = dict(**job, heard=result["text"], command=command, reason=result["reason"], outcome=category,
                   ms=elapsed, seconds=seconds, sha256=hashlib.sha256(wav).hexdigest())
        rows.append(row)
        print(len(rows), job["voice"].split()[1], job["text"], result["text"], command, category, elapsed, flush=True)
        if save_examples and category == "ok" and command in ("tour", "stop") and command not in saved:
            speechfile = HERE / (command + ".wav")
            speechfile.write_bytes(wav)
            saved[command] = dict(file=speechfile.name, text=job["text"], voice=job["voice"], sha256=row["sha256"])
        report = dict(engine="speech.Recognizer + System.Speech.Synthesis", model=recognizer.path.name,
                      speech_sha256=hashlib.sha256(Path(speech.__file__).read_bytes()).hexdigest(),
                      totals=dict(stats), saved=saved, rows=rows)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    return report


if __name__ == "__main__":
    report = run(test_jobs(), HERE / "results.json", save_examples=True)
    print(report["totals"])
    if report["totals"].get("wrong_action", 0) or report["totals"].get("false_activation", 0):
        raise SystemExit("Review activations before using speech")

