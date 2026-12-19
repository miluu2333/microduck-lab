"""The helper can suggest an approved phrase but has no authority to start it."""
from pathlib import Path
import json
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from speech_candidates import decode_for_ui, eligible, suggest
from speech import parse

LAB=Path(__file__).resolve().parent/"voice_lab"/"conditioning"


def missed(text):
    return {"text":text, "command":None,"reason":"不在口令表中"}


def fake(first,second="开始巡线。",noise=.12):
    rec=Mock()
    rec.lock=threading.Lock()
    rec.decode.return_value=first
    rec.model.transcribe.return_value=([SimpleNamespace(text=second,no_speech_prob=noise,avg_logprob=-.52)],None)
    return rec


class VoiceSuggestions(unittest.TestCase):
    def test_only_suggestion(self):
        first=missed("开始循险。")
        result=decode_for_ui(fake(first),b"",paused=True)
        self.assertIsNone(result["command"])
        self.assertEqual(result["text"],"开始循险。")
        self.assertEqual(parse(result["suggestion"]),"line")
        with self.assertRaises(ValueError):
            parse(result["text"])

    def test_no_extra_decoding_when_busy_or_active(self):
        first=missed("开始询检")
        rec=fake(first)
        self.assertEqual(decode_for_ui(rec,b"",paused=False),first)
        with rec.lock:
            self.assertEqual(decode_for_ui(rec,b"",paused=True),first)
        rec.model.transcribe.assert_not_called()

    def test_reject_noise_different_prefix_and_unsafe_action(self):
        first=missed("开始循险")
        for second,noise in (("停止",.01),("开始巡线",.70),("开始巡线",float("nan")),
                             ("开始探索",.1),("赛道巡线",.1),("开始巡线吗",.1)):
            self.assertEqual(suggest(fake(first,second,noise),b"",first),first)

    def test_direct_stop_and_negatives_have_no_retry(self):
        for s in ("不行模式","切换到不行","不要开始巡检","开始别动","开始勿动",
                  "赛道否定","开始循险吗","开始询检？","开始取消","赛道关闭"):
            self.assertFalse(eligible(missed(s)))
        rec=fake({"text":"停止","command":"stop","reason":"已识别"})
        self.assertEqual(decode_for_ui(rec,b"",paused=True)["command"],"stop")
        rec.model.transcribe.assert_not_called()

    def test_evidence_matches_display_only_policy(self):
        def rows(filename):
            return json.loads((LAB/filename).read_text("utf8"))
        original=rows("gated.json")
        trial=original["original"]["rows"]
        other=rows("pairs_gated.json")["rows"]+rows("boundary_gated.json")["rows"]
        self.assertEqual(len({r["sha256"] for r in other}),17)
        self.assertEqual(sum(bool(r["retry"] and r["command"]) for r in trial),5)
        for row in trial+other+original["challenge"]["rows"]:
            if row["retry"]:
                first=missed(row["heard"])
                result=suggest(fake(first,row["second"]),b"",first)
                self.assertIsNone(result["command"])
                self.assertEqual(parse(result["suggestion"]) if "suggestion" in result else None,row["command"])
            if not row["expected"]:
                self.assertIsNone(row["command"])

