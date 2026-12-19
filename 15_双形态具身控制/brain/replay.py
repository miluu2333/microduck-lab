"""Reproduce offline VQA and all 10 kinematic rollouts. Never commands a device."""
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from pc_brain import Brain
from arena import camera
from brain.get_smol import FILES, DEST, digest
from brain.smol_vlm import QUESTION, TOKEN_IDS, COLOURS
from duck_env import speech_path
import numpy as np
import cv2
import onnxruntime

PROMPT = "寻找红色标志并靠近后停稳"


def verify_inputs():
    for name, expected in FILES.items():
        file = DEST / Path(name).name
        if digest(file) != expected:
            raise ValueError("SHA-256 校验失败 " + name)
    speech_path()
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return "tokenizers unavailable, question IDs unchecked"
    tokenizer = Tokenizer.from_file(str(DEST / "tokenizer.json"))
    assert tokenizer.encode(QUESTION).ids == TOKEN_IDS
    for answer, token in COLOURS.items():
        assert tokenizer.encode(" " + answer).ids == [token]
    return "verified"


def classify(b):
    evidence = []
    # World geometry is used only here to render. The brain receives only the RGB image.
    for label, yaw, zh in (("red", 0., "红"), ("green", -1.8, "绿"), ("blue", math.pi, "蓝")):
        for n in range(2):
            stamp = time.monotonic()
            query = b.infer("vlm", PROMPT.replace("红", zh), camera(0., 0., yaw), "walk",
                            dict(session="vqa_" + label, frame_id=n, captured_at=stamp))
            evidence.append(dict(expected=label, yaw=yaw, result=query))
            vote = query["vlm"]
            assert vote["answer"] == label and vote["answer_token"] == vote["greedy_token"]
            assert vote["cached"] == bool(n)
            if not query["ok"]:
                assert not any(query[k] for k in ("vx", "vy", "wz", "ttl_ms"))
            if n:
                assert query["ok"] and abs(query["wz"]) > 0.
    return evidence


def rollout(b, provider, form):
    x = y = yaw = 0.
    trace = []
    drops = 0
    for index in range(180):
        stamp = time.monotonic()
        rgb = camera(x, y, yaw)
        state = dict(rua_fusion=provider == "fusion", session=provider + form,
                     frame_id=index, captured_at=stamp)
        result = b.infer("rua" if provider == "fusion" else provider, PROMPT, rgb, form, state)
        if not result["ok"]:
            assert result["vx"] == result["vy"] == result["wz"] == result["ttl_ms"] == 0
            drops += 1
            continue
        if not trace or trace[-1]["result"]["reason"] != result["reason"]:
            trace.append(dict(step=index, result=result))
        if result["vx"] == result["wz"] == 0:
            assert 1.20 < x < 1.42 and .24 < y < .40
            if provider == "fusion":
                assert any("mini_vla" in t["result"].get("tools", []) for t in trace)
            return dict(provider=provider, form=form, steps=index+1, dropped=drops,
                        pose=[round(v, 4) for v in (x, y, yaw)], trace=trace)
        # Planar first-order response. Neither a body dynamics test nor a real-robot measurement.
        dt = min(.1, result["ttl_ms"] / 1000)
        x += dt * math.cos(yaw) * result["vx"]
        y += dt * math.sin(yaw) * result["vx"]
        yaw += dt * result["wz"]
    raise AssertionError((provider, form, x, y, yaw))


def main():
    verification = verify_inputs()
    b = Brain()
    data = dict(test="arena.camera + ideal planar integration, offline only",
                tokenizer=verification, sha256_files=len(FILES),
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, opencv=cv2.__version__,
                              onnxruntime=onnxruntime.__version__), status=b.status())
    data["colour_questions"] = classify(b)
    data["rollouts"] = []
    for provider in ("fusion", "vlm", "vla", "rua", "rule"):
        for form in ("walk", "roll"):
            test = rollout(b, provider, form)
            data["rollouts"].append(test)
            print(provider, form, test["steps"], test["pose"], flush=True)
    (HERE / "replay.json").write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                                allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

