"""Read-only EasyDuck .epro2 comparison. JSON goes to stdout, Chinese summary to stderr.

python check/scope_compare.py before.epro2 after.epro2
Add --require-conversion to require the new part and new sheet title on all 3 pages.
Exit 0 passes the requested checks, 1 fails them, 2 indicates invalid input.
Only the contents of the exported project are checked. This is not an electrical test.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import zipfile


BOARD = "86913347f9b8e2ad"
SCHEMATIC = "e5cbce4be36ece02"
TARGETS = {"16beb76fd48a74ce": ("左腿", "U4"), "4700b65b0f49c798": ("右腿", "U5"),
           "a36eb9afa6a79e0a": ("头颈", "U6")}
PCBS = {"23c5256d99aa8861", "84cc7b8d57804511", "5b0bd55da425997cee091023974c7bb4"}
STRUCTURAL = {"BOARD", "SCH", "PCB", "SCH_PAGE"}
LIBRARY = {"DEVICE", "FOOTPRINT", "SYMBOL", "MODEL", "MODEL_3D"}
VOLATILE = {"client", "user", "editVersion", "version", "updateTime"}


def digest(data):
    if not isinstance(data, bytes):
        data = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def read_export(path):
    docs, previews = {}, {}
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        if len(names) != len(set(names)):
            raise ValueError("压缩包内存在重复文件名")
        epru, = [n for n in names if n.lower().endswith(".epru")]
        info = json.loads(z.read("project2.json"))
        raw = z.read(epru).decode("utf-8-sig").rstrip("\r\n")
        # EasyEDA omits the record delimiter after the last JSON payload.
        if not raw.endswith("|"):
            raw += "|"
        for n in names:
            if n not in {"project2.json", epru}:
                previews[n] = digest(z.read(n))
    doc = None
    for lineno, line in enumerate(raw.split("\n"), 1):
        line = line.rstrip("\r")
        if not line:
            continue
        if "||" not in line or not line.endswith("|"):
            raise ValueError(f"{path} 第 {lineno} 行不是完整 EPRU 记录")
        head, payload = line[:-1].split("||", 1)
        head = json.loads(head)
        row = json.loads(payload) if payload else None
        kind = head["type"]
        if kind == "DOCHEAD":
            uid = row["uuid"]
            if uid in docs:
                raise ValueError(f"重复文档 {uid}")
            docs[uid] = doc = {"kind": row["docType"], "rows": {}, "metadata": defaultdict(dict)}
            doc["metadata"]["DOCHEAD"] = {k: v for k, v in row.items() if k in VOLATILE}
            row = {k: v for k, v in row.items() if k not in VOLATILE}
        if doc is None:
            raise ValueError("EPRU 文档缺少 DOCHEAD")
        rid = json.dumps([kind, head.get("id")], ensure_ascii=False, separators=(",", ":"))
        # Tickets and deleted records are history. The last live payload wins.
        doc["metadata"]["tickets"][rid] = [head.get("ticket"), head.get("firstTicket")]
        if row is None:
            doc["rows"].pop(rid, None)
            doc["metadata"]["tombstones"][rid] = True
            continue
        if kind in {"ELE_PLACEHOLDER", "META_PLACEHOLDER"}:
            doc["metadata"]["counters"][rid] = row
            continue
        if kind == "META_MODIFY" and set(row) <= {"updateTime"}:
            doc["metadata"]["timestamps"][rid] = row
            continue
        doc["rows"][rid] = row
    for doc in docs.values():
        doc["sha256"] = digest(doc["rows"])
        doc["meta"] = doc["rows"].get('["META","META"]', {})
        doc["deleted"] = doc["rows"].get('["DELETE_DOC","DELETE_DOC"]', {}).get("isDelete", False)
        doc["metadata"] = {k: digest(v) for k, v in doc["metadata"].items()}
    return {"file": str(path), "sha256": digest(Path(path).read_bytes()), "project": info,
            "docs": docs, "previews": previews}


def changed_keys(a, b):
    return sorted((a.keys() ^ b.keys()) | {k for k in a.keys() & b.keys() if a[k] != b[k]})


def part_details(doc):
    attrs = defaultdict(dict)
    components = set()
    for key, value in doc.get("rows", {}).items():
        kind, pid = json.loads(key)
        if kind == "COMPONENT":
            components.add(pid)
        if kind == "ATTR":
            attrs[value["parentId"]][value["key"]] = value["value"]
    result = []
    for pid in sorted(components):
        a = attrs[pid]
        mpn = str(a.get("Manufacturer Part") or "")
        if mpn.upper().startswith(("NDP23A5", "TPS56A37")) or a.get("Designator") in {"U4", "U5", "U6"}:
            result.append({"ref": a.get("Designator"), "mpn": mpn, "lcsc": a.get("Supplier Part")})
    return result


def compare(old, new):
    a, b = old["docs"], new["docs"]
    issues, changes, pages, library, meta_changes = [], [], [], [], defaultdict(list)
    for side, docs in [("before", a), ("after", b)]:
        live = {uid: d for uid, d in docs.items() if not d["deleted"]}
        counts = Counter(d["kind"] for d in live.values())
        if {uid for uid, d in live.items() if d["kind"] == "PCB"} != PCBS:
            issues.append(f"{side} 的 PCB 清单与原项目不符")
        if counts["BOARD"] != 3 or counts["SCH"] != 3 or counts["SCH_PAGE"] != 16:
            issues.append(f"{side} 的板、原理图或有效页面数量与原项目不符")
        if (live.get(BOARD, {}).get("meta", {}).get("title") != "MaixCAM Pro 扩展板"
                or live.get(SCHEMATIC, {}).get("meta", {}).get("board") != BOARD):
            issues.append(f"{side} 的目标板和原理图关联无效")
        for uid in TARGETS:
            d = live.get(uid, {})
            if d.get("kind") != "SCH_PAGE" or d.get("meta", {}).get("schematic") != SCHEMATIC:
                issues.append(f"{side} 的目标页面缺失或所属原理图错误 {uid}")
    project_changes = changed_keys(old["project"], new["project"])
    if set(project_changes) - {"editorVersion"}:
        issues.append("项目属性已改变")
    for uid in sorted(a.keys() | b.keys()):
        x, y = a.get(uid, {}), b.get(uid, {})
        kind = (x or y)["kind"]
        mx, my = x.get("meta", {}), y.get("meta", {})
        changed = x.get("sha256") != y.get("sha256")
        if x and y:
            for field in changed_keys(x["metadata"], y["metadata"]):
                meta_changes[field].append(uid)
        if not changed and kind not in STRUCTURAL:
            continue
        row = {"type": kind, "uuid": uid, "before": mx.get("title"), "after": my.get("title"),
               "changed": changed, "sha256_before": x.get("sha256"), "sha256_after": y.get("sha256")}
        if changed:
            xr, yr = x.get("rows", {}), y.get("rows", {})
            ids = changed_keys(xr, yr)
            row["records_changed"] = dict(Counter(json.loads(k)[0] for k in ids))
            row["record_examples"] = [json.loads(k) for k in ids[:5]]
        if kind in STRUCTURAL:
            row["parent"] = my.get("schematic") or my.get("board")
            row["archived"] = (y or x)["deleted"]
            pages.append(row)
            if uid in TARGETS:
                label, ref = TARGETS[uid]
                row["target"] = label
                row["parts_before"], row["parts_after"] = part_details(x), part_details(y)
                row["part_updated"] = (len(row["parts_after"]) == 1
                                       and row["parts_after"][0]["ref"] == ref
                                       and row["parts_after"][0]["mpn"].strip().upper() == "NDP23A5QB")
                title = str(my.get("title") or "")
                row["title_updated"] = label in title and "NDP23A5QB" in title.upper() and "TPS56A37" not in title.upper()
                if set(changed_keys(mx, my)) - {"title"}:
                    issues.append(f"目标页结构变化 {uid}")
            elif changed:
                issues.append(f"范围外文档变化 {kind} {uid}")
        elif kind in LIBRARY:
            row["action"] = "added" if not x else "removed" if not y else "modified"
            library.append(row)
            if x:
                issues.append(f"原有库文档变化 {kind} {uid}")
        else:
            changes.append(row)
            # New cached glyphs may be embedded when a new note is saved.
            if kind not in {"FONT", "BLOB"} or any(y.get("rows", {}).get(k) != v for k, v in x.get("rows", {}).items()):
                issues.append(f"全局文档变化 {kind} {uid}")
    targets = [p for p in pages if p.get("target")]
    protected = [p for p in pages if p["type"] == "SCH_PAGE" and not p.get("target") and not p["archived"]]
    pcbs = [p for p in pages if p["type"] == "PCB"]
    return {
        "scope_ok": not issues, "issues": issues,
        "all_parts_updated": len(targets) == 3 and all(p["part_updated"] for p in targets),
        "all_titles_updated": len(targets) == 3 and all(p["title_updated"] for p in targets),
        "unchanged_pcbs": sum(not p["changed"] for p in pcbs), "pcb_count": len(pcbs),
        "unchanged_other_pages": sum(not p["changed"] for p in protected), "other_page_count": len(protected),
        "exports": [{k: obj[k] for k in ("file", "sha256", "project")} for obj in [old, new]],
        "project_fields_changed": project_changes, "documents": sorted(pages, key=lambda p: (p["type"], p["uuid"])),
        "library_changes": library, "other_changes": changes,
        "export_metadata_changed": dict(meta_changes), "preview_files_changed": changed_keys(old["previews"], new["previews"]),
        "method": "SHA-256 of live EPRU payloads keyed by record type and ID. Compare PCB and sheet objects including geometry, attributes and nets. Report DOCHEAD provenance, timestamps, ticket history, tombstones, placeholder counters and previews separately. No ERC or physical validation."
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--require-conversion", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    try:
        report = compare(read_export(args.before), read_export(args.after))
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        print(json.dumps({"scope_ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    report["passed"] = report["scope_ok"] and (not args.require_conversion or
                       (report["all_parts_updated"] and report["all_titles_updated"]))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"范围检查{'通过' if report['scope_ok'] else '未通过'}。"
          f"PCB 内容一致 {report['unchanged_pcbs']}/{report['pcb_count']}，"
          f"其他有效原理图页一致 {report['unchanged_other_pages']}/{report['other_page_count']}。", file=sys.stderr)
    for row in report["documents"]:
        if row.get("target"):
            mpns = ", ".join(f"{p['ref']} {p['mpn']}" for p in row["parts_after"])
            print(f"  {row['before']} → {row['after']}  {mpns}", file=sys.stderr)
    for issue in report["issues"]:
        print(f"  {issue}", file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
