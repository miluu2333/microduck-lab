"""Derive results from recorded evidence, no inference or model load."""
import json
from pathlib import Path
import statistics

from compare import HERE, PROMPTS, sha, sources, speech


def load(name):
    return json.loads((HERE / (name+".json")).read_text(encoding="utf-8"))


def stats(rows):
    positive = [r for r in rows if r["expected"] is not None]
    negative = [r for r in rows if r["expected"] is None]
    return dict(total=len(rows), positives=len(positive),
                hits=sum(r["command"] == r["expected"] for r in positive),
                wrong=sum(r["command"] not in (None, r["expected"]) for r in positive),
                negatives=len(negative), rejected=sum(r["command"] is None for r in negative),
                median_ms=statistics.median(r["ms"] for r in rows))


def describe(row):
    return " / ".join([row["text"], row.get("voice", "").replace("Microsoft ", ""),
                       row["baseline_heard"], row["heard"]])


def main():
    base = sources()
    final = load("full_terms")
    extra = load("challenge_terms")
    control = load("challenge_baseline")
    rows = final["rows"]
    assert len(rows) == len(base) == 96
    assert len(extra["rows"]) == len(control["rows"]) == 14
    assert len({row["sha256"] for row in rows}) == 96
    assert all(load(name)["speech_sha256"] == final["speech_sha256"] for name in
               ("challenge_baseline", "challenge_terms", "pilot_terms", "pilot_context"))
    assert all(before["sha256"] == after["sha256"] and before["command"] == after["baseline"]
               for before, after in zip(base, rows))
    assert all(b["sha256"] == n["sha256"] for b,n in zip(control["rows"],extra["rows"]))
    assert all(command not in final["settings"]["hotwords"] for command in speech.TABLE)
    assert all(command not in PROMPTS["context"]["initial_prompt"] for command in speech.TABLE)
    for word in ("不行模式", "切换到不行", "不要开始巡线", "不要左转"):
        try:
            speech.parse(word)
        except ValueError:
            continue
        raise AssertionError(word)

    baseline, current, prior_extra, current_extra = [stats(x) for x in
                                                     (base, rows, control["rows"], extra["rows"])]
    assert baseline["hits"] == 43 and baseline["rejected"] == 38
    by_action = {}
    for cmd in dict.fromkeys(row["expected"] for row in rows if row["expected"]):
        selected = [r for r in rows if r["expected"] == cmd]
        by_action[cmd] = dict(n=len(selected), old=sum(r["baseline"] == cmd for r in selected),
                              new=sum(r["command"] == cmd for r in selected))
    gain = [describe(r) for r in rows if r["expected"] and
            r["baseline"] != r["expected"] == r["command"]]
    loss = [describe(r) for r in rows if r["expected"] and
            r["baseline"] == r["expected"] != r["command"]]
    suspicious = [r["text"] for r in rows + extra["rows"] if not r["expected"] and r["command"]]
    collisions = [(a["text"], b["text"]) for a in rows for b in extra["rows"]
                  if a["sha256"] == b["sha256"] and a["expected"] != b["expected"]]
    hit_delta = current["hits"] - baseline["hits"]
    recommendation = (hit_delta > 0 and not suspicious and not current["wrong"]
                      and not current_extra["wrong"] and by_action["stop"]["new"] == by_action["stop"]["n"])
    result = dict(original_audio_matched=96, comparison_audio_matched=14, original=baseline, terms=current,
                  by_action=by_action, improvement_count=hit_delta, gains=gain, regressions=loss,
                  additional_original=prior_extra, additional_terms=current_extra,
                  additional_or_original_false_activations=suspicious,
                  identical_audio_opposite_labels=collisions,
                  later_offline_trial_recommended=recommendation,
                  speech_unchanged=sha(Path(speech.__file__).read_bytes())==final["speech_sha256"])
    (HERE / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n",
                                          encoding="utf8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

