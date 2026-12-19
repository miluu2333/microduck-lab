"""Quick simulator integration: in-memory UI messages, asynchronous PC inference, no I/O."""
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from pilot import Pilot
from pc_brain import Brain


def episode(brain, form, provider, fusion):
    p = Pilot(engine="quick", form=form, brain=brain)
    seq = 0

    def send(op, **kwargs):
        nonlocal seq
        seq += 1
        p.command(dict(op=op, client="local_replay", seq=seq, epoch=p.epoch,
                       stamp=time.monotonic(), **kwargs))

    try:
        send("start", mode="brain", provider=provider, fusion=fusion, prompt="寻找红色标志并靠近后停稳")
        observations = []
        next_ping = time.monotonic() + .28
        for _ in range(1600):
            if p.mode == "idle":
                break
            if time.monotonic() >= next_ping:
                send("keep")
                next_ping = time.monotonic() + .28
            p.tick()
            if not observations or p.reason != observations[-1]["reason"]:
                observations.append(dict(step=p.steps, reason=p.reason, cmd=[p.v, p.w], backend=p.backend))
            if p.pending:
                time.sleep(.002)
        info = p.snapshot()
        result = dict(engine="quick", provider=provider, fusion=fusion, form=form, steps=p.steps,
                      pose=info["pose"], cmd=info["cmd"], mode=info["mode"], trace=observations)
        print(provider, fusion, form, p.steps, info["pose"]["x"], info["mode"], info["reason"], flush=True)
        assert info["mode"] == "idle" and info["cmd"] == [0., 0.]
        assert 1.15 < info["pose"]["x"] < 1.50 and not info["fault"]
        assert any(o["cmd"][0] > 0 for o in observations)
        return result
    finally:
        p.close()


if __name__ == "__main__":
    brain = Brain()
    episodes = [episode(brain, form, provider, fusion)
                for provider, fusion in [("rua", True), ("vla", False)]
                for form in ("walk", "roll")]
    (HERE / "pilot_replay.json").write_text(
        json.dumps(episodes, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

