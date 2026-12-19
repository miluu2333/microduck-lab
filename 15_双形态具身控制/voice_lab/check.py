"""Lightweight offline safety and UI integration checks. No playback or microphone."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ["HF_HUB_OFFLINE"] = "1"
import speech


def reject(s):
    try:
        speech.parse(s)
    except ValueError:
        return
    raise AssertionError(f"Unexpected activation for {s!r}")


def parser_checks():
    targets = {
        "執行綜合任務。": "tour", "開始巡檢": "tour", " 停 車！": "stop",
        "向前移動": "forward", "左轉": "left", "向右轉。": "right", "開始探索": "explore",
        "尋找紅色標誌": "mission", "賽道巡線": "line", "沿線行駛": "line",
        "開啟雲臺": "look", "切換到步行": "walk", "切換到滑行": "roll", "查詢狀態": "status",
        "報告狀態": "status", "當前狀態": "status",
        "切換到行走模式": "walk", "切換到輪滑模式": "roll",
    }
    for text, action in targets.items():
        try:
            assert speech.parse(text) == action, text
        except ValueError as e:
            raise AssertionError(f"Failed to normalize {text!r}") from e
    rejected = 0
    for text, action in speech.TABLE.items():
        assert speech.parse(text) == action
        for sample in ("不" + text, "不要" + text, "别" + text, "別" + text, "禁止" + text,
                       "取消" + text, "请不要" + text, "他刚才说" + text, text + "吗", text + "？",
                       "先" + text + "然后停止", "请问可以" + text, text + "然后向前走"):
            reject(sample)
            rejected += 1
    for invalid in (None, False, 1, "", " ", "向前走" * 20, "无关口令", "开始询检", "开始寻减",
                    "巡线", "云台", "向前，走", "不。要左转", "不是开始探索", "左转。右转",
                    "切换到不行", "不行模式", "切换到滑型", "划形模式", "赛道寻衅"):
        reject(invalid)
        rejected += 1
    return dict(traditional=len(targets), approved=len(speech.TABLE), rejected=rejected)


def transcript_checks(report):
    affected = []
    for row in report["rows"]:
        try:
            parsed = speech.parse(row["heard"])
        except ValueError:
            parsed = None
        if parsed != row["command"] and row["reason"] != "置信度低，已拒绝":
            affected.append({"heard":row["heard"], "command":row["command"], "after":parsed})
        if row["expected"] is None:
            assert parsed is None, row
    return dict(checked=len(report["rows"]), changed=affected,
                speech_sha256=hashlib.sha256(Path(speech.__file__).read_bytes()).hexdigest())


def pilot_checks(report, wav=False):
    # By default, replay transcripts. With --wav, re-run Whisper on both saved files.
    from pilot import Pilot
    p = Pilot(engine="quick", form="walk")
    events = []
    try:
        for seq, expected in enumerate(("tour", "stop"), 1):
            example = report["saved"][expected]
            raw = (HERE / (expected+".wav")).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            assert digest == example["sha256"]
            row = next(row for row in report["rows"] if row["sha256"] == digest)
            assert row["outcome"] == "ok" and row["command"] == expected
            text = row["heard"]
            if wav:
                result = p.recognizer.decode(raw)
                assert result["command"] == expected, result
                text = result["text"]
            assert speech.parse(text) == expected
            p.command(dict(op="voice", text=text, stamp=time.monotonic(),
                           client="voice_replay", seq=seq, epoch=p.epoch))
            if expected == "tour":
                assert p.mode == "line" and p.tour and p.tour.phase == "lap"
            else:
                assert p.mode == "idle" and p.tour is None and (p.v, p.w) == (0., 0.)
            events.append(dict(wav=example["file"], decoded_wav=wav, recognized=text, command=expected,
                               mode=p.mode, tour=p.tour.label if p.tour else None,
                               command_velocity=[p.v, p.w], steps=p.steps))
    finally:
        p.close()
    return events


if __name__ == "__main__":
    data = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    extra = HERE / "form_results.json"
    if extra.is_file():
        data["rows"].extend(json.loads(extra.read_text(encoding="utf8"))["rows"])
    outcome = dict(parser=parser_checks(), transcripts=transcript_checks(data),
                   pilot=pilot_checks(data, "--wav" in sys.argv))
    (HERE / "checks.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf8")
    print(outcome)

