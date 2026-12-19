"""读一份 metrics.json，告诉你哪里坏了、怎么查。

用法
----
    .venv\\Scripts\\python tools\\diagnose.py out\\onboard\\metrics.json
    .venv\\Scripts\\python tools\\diagnose.py out\\accept\\synthetic\\metrics.json
    .venv\\Scripts\\python tools\\run_live.py ... && python tools\\diagnose.py out\\live\\metrics.json

退出码：有"严重"条目返回 1，只有警告/提示返回 0。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from duckvis.diagnose import CRIT, diagnose, format_report   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("metrics", nargs="?", default="", help="metrics.json 路径")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    args = ap.parse_args()

    if not args.metrics:
        ap.print_help()
        return 2
    if not os.path.exists(args.metrics):
        print(f"找不到 {args.metrics}")
        return 2

    with open(args.metrics, encoding="utf-8") as f:
        m = json.load(f)

    findings = diagnose(m)
    if args.json:
        print(json.dumps([f.__dict__ for f in findings], ensure_ascii=False, indent=2))
    else:
        n = m.get("n_frames", "?")
        src = m.get("replay", {}).get("file") or m.get("config", {}).get("seed", "")
        print(f"=== 诊断 {args.metrics}（{n} 帧{'，' + str(src) if src else ''}）===")
        print(format_report(findings))
        print()
        n_crit = sum(1 for f in findings if f.level == CRIT)
        print(f"共 {len(findings)} 条，其中严重 {n_crit} 条。")

    return 1 if any(f.level == CRIT for f in findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
