"""Independent unsupported and negated speech examples for restricted second-pass checks."""
from restricted import KEY, c, read, save, gated, eligible, select


def reject_tests():
    accepted = dict(heard="开始巡检", command="tour", reason="已识别")
    failed = dict(heard="开始询检", command=None, reason="不在口令表中")
    assert select(failed, accepted) == "tour"
    for sentence in ("不行模式", "切换到不行", "不要巡检", "开始别动", "开始取消", "赛道暂停",
                     "不要开始巡检", "开始巡检吗", "开始巡检？", "赛道询检", "别开始巡线", "開始停車"):
        assert select(dict(failed, heard=sentence), accepted) is None
    assert select(dict(failed, reason="置信度低，已拒绝"), accepted) is None
    assert select(dict(failed, command="stop"), accepted) == "stop"
    assert select(failed, dict(accepted, command=None, reason="置信度低，已拒绝")) is None
    assert select(failed, dict(accepted, heard="切换到步行", command="walk")) is None
    assert select(failed, dict(accepted, heard="开始综合任务")) is None


def main():
    reject_tests()
    phrases = ("开始训练", "开始巡演", "开始寻人", "赛道检修", "赛道封闭", "开始寻衅", "开始别动", "不要巡线")
    jobs = [dict(text=text, voice=c.bench.VOICES[i % 2], expected=None, rate=0, corpus="boundary")
            for i, text in enumerate(phrases)]
    samples = list(zip(jobs, c.bench.audio(jobs)))
    decoder = c.Decoder()
    print(c.evaluate(decoder, samples, "baseline", "boundary"))
    baseline = read("boundary_baseline")
    retries = [sample for sample, first in zip(samples, baseline) if eligible(first)]
    if retries:
        print(c.evaluate(decoder, retries, KEY, "boundary"))
    report = gated(baseline, read("boundary_restricted") if retries else [])
    save("boundary_gated", report)
    print(report["gated"])


if __name__ == "__main__":
    main()

