"""Fill both TTS voices for six unsupported phrases, reusing the first boundary run by SHA."""
from restricted import KEY, c, read, save, gated, eligible

PHRASES = ("开始训练", "开始巡演", "开始巡查", "赛道训练", "开始寻人", "赛道巡逻")


def main():
    before = read("boundary_baseline")
    after = read("boundary_restricted")
    all_jobs = [dict(text=text, voice=voice, expected=None, rate=0, corpus="unsupported")
                for text in PHRASES for voice in c.bench.VOICES]
    items = list(zip(all_jobs, c.bench.audio(all_jobs)))
    seen = {r["sha256"] for r in before}
    new = [(j, w) for j,w in items if c.sha(w) not in seen]
    decoder = c.Decoder()
    print(c.evaluate(decoder, new, "baseline", "pairs"))
    before.extend(read("pairs_baseline"))
    observed = {r["sha256"]: r for r in before}
    rows = [observed[c.sha(w)] for j, w in items]
    assert len(rows)==12 and all((r["text"],r["voice"])==(j["text"],j["voice"])
                                for r,j in zip(rows, all_jobs))
    done = {r["sha256"] for r in after}
    retry = [(j,w) for (j,w),r in zip(items, rows) if eligible(r) and r["sha256"] not in done]
    print(c.evaluate(decoder, retry, KEY, "pairs"))
    after.extend(read("pairs_restricted"))
    table = gated(rows, after)
    save("pairs_gated", table)
    print(table["first"], table["gated"], table["retried"])
    for r in table["rows"]:
        print(r["voice"],r["text"],r["heard"],r["second"],r["command"])


if __name__ == "__main__":
    main()

