"""Offline Mandarin. Only the complete approved phrase may start a motion."""
import io
import os
from pathlib import Path
import re
from threading import Lock
import unicodedata

from duck_env import speech_path
import numpy as np

WORDS = {
    "tour": ("综合任务", "执行综合任务", "开始综合任务", "开始巡检", "执行巡检任务"),
    "stop": ("停止", "停止探索", "停下", "停车", "急停", "停", "取消"),
    "forward": ("前进", "向前", "向前走", "向前走一步", "向前移动"),
    "back": ("后退", "往后退", "向后退"),
    "left": ("左转", "向左转", "往左转"),
    "right": ("右转", "向右转", "往右转"),
    "line": ("开始巡线", "沿线行驶", "赛道巡线", "自动巡线", "开始赛道巡线"),
    "look": ("跟踪红色标志", "打开云台", "开启云台", "视觉云台", "云台跟踪"),
    "explore": ("开始探索", "开始建图", "自主探索", "广度搜索", "开始搜索", "开始自主探索"),
    "mission": ("寻找红色标志", "找红色标志", "找到红色标志", "寻找红色标志并停下"),
    "walk": ("切换到步行", "步行模式", "切换步行模式", "切换到行走模式"),
    "roll": ("切换到滑行", "滑行模式", "轮滑模式", "切换滑行模式", "切换到轮滑模式"),
    "status": ("报告状态", "查询状态", "当前状态"),
}
TABLE = {word: action for action, choices in WORDS.items() for word in choices}
TRANS = str.maketrans("進後轉開啟線蹤紅標誌圖態尋換輪車動視雲臺廣報詢綜務執檢", "进后转开启线踪红标志图态寻换轮车动视云台广报询综务执检")
TRANS.update(str.maketrans("賽駛狀當", "赛驶状当"))


def parse(text):
    if not isinstance(text, str) or not 0 < len(text) <= 48:
        raise ValueError("口令长度无效")
    word = unicodedata.normalize("NFKC", text).strip().rstrip("。.!！").strip().translate(TRANS)
    word = re.sub(r"\s+", "", word)
    if word not in TABLE:
        raise ValueError("未识别整句口令，保持停车")
    return TABLE[word]


def model_path():
    path = os.environ.get("DUCK_WHISPER_PATH")
    roots = ([Path(path)] if path else sorted(
        (Path.home() / ".cache/huggingface/hub/models--Systran--faster-whisper-small/snapshots").glob("*")))
    return next((p for p in roots if all((p / f).is_file() for f in ("model.bin", "config.json", "tokenizer.json"))), None)


class Recognizer:
    def __init__(self):
        self.path = model_path()
        self.model = None
        self.lock = Lock()

    @staticmethod
    def samples(data):
        if len(data) > 2_500_000 or not data:
            raise ValueError("音频大小无效，最多 2.5 MB")
        speech_path()
        import av
        # Use a byte buffer. Never resolve paths from the browser.
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        parts = []
        count = 0
        with av.open(io.BytesIO(data), mode="r", options={"protocol_whitelist": "pipe"}) as container:
            if not container.streams.audio or container.format.name not in (
                    "wav", "mp3", "flac", "ogg", "matroska,webm", "mov,mp4,m4a,3gp,3g2,mj2", "aac"):
                raise ValueError("请选择 WAV、WebM、M4A、AAC、MP3 或 OGG 语音")
            for frame in container.decode(audio=0):
                for pcm in resampler.resample(frame):
                    count += pcm.samples
                    if count > 8 * 16000:
                        raise ValueError("语音请控制在 8 秒内")
                    parts.append(pcm.to_ndarray().reshape(-1))
            parts.extend(pcm.to_ndarray().reshape(-1) for pcm in resampler.resample(None))
        if count < 2400:
            raise ValueError("声音太短")
        x = np.concatenate(parts).astype("float32") / 32768.
        if np.max(np.abs(x)) < .012 or np.sqrt(np.mean(x*x)) < .002:
            raise ValueError("未检测到有效声音")
        return x

    def decode(self, data):
        if self.path is None:
            raise ValueError("本机未找到 Whisper small 权重")
        if not self.lock.acquire(blocking=False):
            raise ValueError("上一段语音仍在识别")
        try:
            pcm = self.samples(data)
            if self.model is None:
                from faster_whisper import WhisperModel
                self.model = WhisperModel(str(self.path), device="cpu", compute_type="int8",
                                          cpu_threads=4, local_files_only=True)
            segments, _ = self.model.transcribe(pcm, language="zh", beam_size=3,
                                                 condition_on_previous_text=False, temperature=0)
            segments = list(segments)
            text = "".join(s.text for s in segments).strip()
            if not text:
                raise ValueError("未识别到口令")
            try:
                command = parse(text)
            except ValueError:
                return dict(text=text, command=None, reason="不在口令表中")
            if command != "stop" and any(s.no_speech_prob > .65 or s.avg_logprob < -1.0 for s in segments):
                return dict(text=text, command=None, reason="置信度低，已拒绝")
            return dict(text=text, command=command, reason="已识别")
        finally:
            self.lock.release()

