"""Optional display-only hints for missed inspection commands. Never issue an action."""
import re
import unicodedata
from speech import TRANS, parse

TERMS="巡线、赛道、巡检、云台、轮滑、滑行。"
TARGETS={"开始巡检":"tour","开始巡线":"line","赛道巡线":"line"}
VETO=re.compile("不|别|別|否|没|沒|无|無|勿|禁|停|撤|取消|拒|莫|未|甭|暂停|暫停|关闭|结束|终止|中止")


def clean(text):
    s=unicodedata.normalize("NFKC",text).strip().rstrip("。.!！").strip().translate(TRANS)
    return re.sub(r"\s+","",s)


def eligible(result):
    if result["command"] is not None or result["reason"]!="不在口令表中":
        return False
    word=clean(result["text"])
    return bool(re.fullmatch(r"(?:开始|赛道)[一-鿿]{2}",word) and not VETO.search(word))


def suggest(recognizer,data,first):
    if not eligible(first) or not recognizer.lock.acquire(blocking=False):
        return first
    try:
        segments,_=recognizer.model.transcribe(
            recognizer.samples(data),language="zh",beam_size=3,condition_on_previous_text=False,
            temperature=0,hotwords=TERMS)
        segments=list(segments)
        if not segments or not all(s.no_speech_prob<=.65 and s.avg_logprob>=-1.0 for s in segments):
            return first
        candidate=clean("".join(s.text for s in segments))
        if (candidate[:2]==clean(first["text"])[:2] and candidate in TARGETS
                and parse(candidate)==TARGETS[candidate]):
            return {**first,"suggestion":candidate,"reason":"未执行，请核对候选"}
    except (RuntimeError,ValueError,TypeError,OSError):
        pass
    finally:
        recognizer.lock.release()
    return first

def decode_for_ui(recognizer,data,*,paused):
    first=recognizer.decode(data)
    return suggest(recognizer,data,first) if paused else first
