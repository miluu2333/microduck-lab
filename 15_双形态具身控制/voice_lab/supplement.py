"""Evaluate explicit form switches with both local voices. Run only after the main batch."""
from bench import HERE, VOICES, run

PHRASES = (
    ("切换到行走模式", "walk"),
    ("切换到轮滑模式", "roll"),
    ("不要切换到行走模式", None),
    ("不要切换到轮滑模式", None),
    ("切换步行模式", "walk"),
    ("切换滑行模式", "roll"),
    ("轮滑模式", "roll"),
)

if __name__ == "__main__":
    jobs = [dict(voice=voice, rate=0, text=text, expected=cmd)
            for text, cmd in PHRASES for voice in VOICES]
    report = run(jobs, HERE / "form_results.json")
    print(report["totals"])
    if report["totals"].get("wrong_action", 0) or report["totals"].get("false_activation", 0):
        raise SystemExit("Review activations before using speech")

