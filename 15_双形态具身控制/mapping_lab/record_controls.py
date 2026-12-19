"""Replay the eight Pilot tasks with storage confined to this directory."""
from pathlib import Path
import sys

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB.parent))
from checks.check_control import run


def main():
    for engine in ("quick","physics"):
        for form in ("walk","roll"):
            for task in ("goal","explore"):
                result = run(engine,form,task,LAB)
                expected = "已到达" if task == "goal" else "可达前沿已探索"
                assert result["paused"] and result["reason"] == expected, result
                assert result["min_clearance_m"] > (.16 if form == "walk" else .20), result
                if task == "explore":
                    assert result["coverage"] > .5, result


if __name__ == "__main__":
    main()

