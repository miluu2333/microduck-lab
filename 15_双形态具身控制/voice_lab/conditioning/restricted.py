"""Evaluate a six-term prompt, then a strictly gated second pass. Offline only."""
import json
import re
import unicodedata

import compare as c
from report import stats

KEY = "restricted"
c.PROMPTS[KEY] = {"hotwords": "巡线、赛道、巡检、云台、轮滑、滑行。"}
RETRY_TARGETS = {"开始巡检": "tour", "开始巡线": "line", "赛道巡线": "line"}
REJECT = re.compile("不|别|別|否|没|沒|无|無|勿|禁|停|撤|取消|拒|莫|未|甭|暂停|暫停|关闭|结束|终止|中止")


def normalized(text):
    value = unicodedata.normalize("NFKC", text).strip().rstrip("。.!！").strip().translate(c.speech.TRANS)
    return re.sub(r"\s+", "", value)


def eligible(first):
    if first["command"] is not None or first["reason"] != "不在口令表中":
        return False
    word = normalized(first["heard"])
    return bool(re.fullmatch(r"(?:开始|赛道)[一-鿿]{2}", word) and not REJECT.search(word))


def select(first, retry):
    if not eligible(first):
        return first["command"]
    word = normalized(retry["heard"])
    if word[:2] == normalized(first["heard"])[:2] and word in RETRY_TARGETS:
        if retry["command"] == RETRY_TARGETS[word] and retry["reason"] == "已识别":
            return retry["command"]
    return None


def read(name):
    return json.loads((c.HERE / (name + ".json")).read_text(encoding="utf8"))["rows"]


def save(name, result):
    (c.HERE / (name + ".json")).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def gated(rows, candidates):
    retry = {row["sha256"]: row for row in candidates}
    output = []
    for row in rows:
        second = retry[row["sha256"]] if eligible(row) else None
        cmd = select(row, second)
        output.append(dict(text=row["text"], voice=row["voice"], expected=row["expected"],
                           heard=row["heard"], baseline=row["command"], retry=second is not None,
                           second=second["heard"] if second else None, command=cmd,
                           outcome=c.outcome(row["expected"], cmd),
                           ms=row["ms"] + (second["ms"] if second else 0), sha256=row["sha256"]))
    return dict(first=stats(rows), gated=stats(output), retried=sum(r["retry"] for r in output), rows=output)


def main():
    controls = read("challenge_baseline")
    challenges = c.challenges()
    assert len(controls) == len(challenges) == 14
    assert all(c.sha(w) == r["sha256"] for (_, w), r in zip(challenges, controls))
    base = c.sources()
    retry_only = c.original([r for r in base if eligible(r)])
    decoder = c.Decoder()
    print(c.evaluate(decoder, challenges, KEY, "challenge"))
    print(c.evaluate(decoder, retry_only, KEY, "eligible"))
    original = gated(base, read("eligible_restricted"))
    challenge = gated(controls, read("challenge_restricted"))
    save("gated", dict(settings=c.PROMPTS[KEY], original=original, challenge=challenge))
    print(original["gated"], challenge["gated"])


if __name__ == "__main__":
    main()

