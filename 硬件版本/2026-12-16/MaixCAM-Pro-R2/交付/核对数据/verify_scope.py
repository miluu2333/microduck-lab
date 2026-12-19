"""Offline scope checks for EasyDuck PCB_1. Never opens or edits the live project.

  python -B verify_scope.py baseline.epro2 synced.epro2 --sync
  python -B verify_scope.py synced.epro2 finish.epro2 --allow movable.json
  python -B verify_scope.py baseline.epro2 finish.epro2 --sync --allow movable.json

--allow accepts a designator list (whitespace or comma separated), a JSON array,
or {"movable": ["C10", ...]}. With --sync only, automatic staging of replacement
parts with new Unique IDs is allowed unless an explicit movement list is supplied.
The 15 fixed parts are never eligible. JSON to stdout, Chinese summary to stderr.
Exit 0 = scope passed, 1 = unexpected change, 2 = invalid input.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "check"))
from scope_compare import BOARD, PCBS, TARGETS, changed_keys, digest, read_export

PROJECT = "a4b16487bf9f45ee9432eb75375280d4"
PCB = "23c5256d99aa8861"
FIXED = set("J1 J2 J7 U2 U3 U9 U1 C1 R1 R2 R3 R4 R7 R17 R18".split())
PART_ROWS = {"COMPONENT", "PAD_NET", "ATTR"}
POS = {"x", "y", "angle", "layerId"}
PAD_GEOMETRY = ("num", "layerId", "centerX", "centerY", "defaultPad", "padAngle",
                "specialPad", "padType", "plated")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_moves(path):
    if not path:
        return set()
    raw = path.read_text(encoding="utf-8-sig").strip()
    if raw.startswith(("[", "{")):
        items = json.loads(raw)
        if isinstance(items, dict):
            items = items["movable"]
    else:
        items = re.split(r"[\s,，]+", raw) if raw else []
    if not isinstance(items, list) or not all(isinstance(x, str) and x.strip() for x in items):
        raise ValueError("移动清单须包含有效位号")
    return {x.strip() for x in items}


def read_netlist(path):
    data = load_json(path)
    if "result" in data:
        ctx = data["context"]
        if not data.get("ok") or ctx.get("projectUuid") != PROJECT or ctx["documentUuid"] not in TARGETS:
            raise ValueError("网表来源工程或图页不匹配")
        item, = [a for a in data["artifacts"] if a["kind"] == "schematic_netlist"]
        source = Path(item["path"])
        if not source.is_file():
            source = path.parent / ".easyeda" / "artifacts" / re.split(r"[\\/]", item["path"])[-1]
        if digest(source.read_bytes()) != item["sha256"]:
            raise ValueError("网表与官方导出记录校验和不符")
        path, data = source, load_json(source)
    if data["projectId"] != PROJECT:
        raise ValueError("网表工程 UUID 与 EasyDuck 不一致")
    expected = {v["props"]["Designator"]: v for v in data["components"].values()}
    if len(expected) != len(data["components"]):
        raise ValueError("原理图网表有重复位号")
    return expected, digest(path.read_bytes())


def rows_by_kind(doc):
    rows = defaultdict(dict)
    for raw_key, value in doc["rows"].items():
        kind, key = json.loads(raw_key)
        rows[kind][key] = value
    return rows


def unpack(export):
    docs = export["docs"]
    if {uid for uid, d in docs.items() if d["kind"] == "PCB" and not d["deleted"]} != PCBS:
        raise ValueError("三块 PCB 的 UUID 与原项目不一致")
    target = docs[PCB]
    if target["meta"]["board"] != BOARD or target["meta"]["title"] != "PCB_1":
        raise ValueError("目标 PCB 与 MaixCAM Pro 扩展板关联不符")
    rows = rows_by_kind(target)
    attrs, pads = defaultdict(dict), defaultdict(dict)
    for key, v in rows["ATTR"].items():
        attrs[v["parentId"]][v["key"]] = v["value"]
    for key, v in rows["PAD_NET"].items():
        _, owner, pin, local_id = json.loads(key)
        if local_id in pads[owner]:
            raise ValueError(f"焊盘重复 {owner}/{local_id}")
        pads[owner][local_id] = (pin, v["padNet"])
    if (attrs.keys() | pads.keys()) - rows["COMPONENT"].keys():
        raise ValueError("发现无所属器件的实例属性或焊盘网络")
    parts = {}
    for pid, c in rows["COMPONENT"].items():
        a = attrs[pid]
        ref = a["Designator"]
        if not ref or ref in parts:
            raise ValueError(f"空位号或重复位号 {ref}")
        shape = rows_by_kind(docs[a["Footprint"]])["PAD"]
        if {k: v["num"] for k, v in shape.items()} != {k: p[0] for k, p in pads[pid].items()}:
            raise ValueError(f"{ref} 的实物焊盘与原生封装清单不一致")
        # The same pin number may appear on several distinct copper pads.
        connections = sorted(pads[pid].values())
        geom = sorted(digest({k: v.get(k) for k in PAD_GEOMETRY}) for v in shape.values())
        parts[ref] = {
            "pid": pid, "uid": c["attrs"]["Unique ID"], "device": a["Device"],
            "footprint": a["Footprint"], "position": [c["x"], c["y"], c["angle"] % 360, c["layerId"]],
            "pads": connections, "pad_geometry": digest(geom), "pad_definition": digest(shape),
            "component": c, "attributes": a,
        }
    if len({p["uid"] for p in parts.values()}) != len(parts):
        raise ValueError("PCB 上存在重复 Unique ID")
    return rows, parts


def group(kind, v):
    if kind == "REGION":
        return "regions_keepouts"
    if kind in {"HOLE", "SLOT", "CUTOUT"} or kind == "FILL" and v.get("layerId") == 12:
        return "holes_cutouts"
    if kind == "VIA":
        return "vias"
    if kind in {"POUR", "POURED"}:
        return "pours"
    if kind in {"LINE", "ARC", "POLY", "FILL", "PAD", "CIRCLE", "TRACK", "SOLID"}:
        if v.get("layerId") == 11:
            return "board_outline"
        if v.get("layerId") in {3, 4}:
            return "silkscreen"
        return "non_component_copper"
    return "silkscreen" if kind == "STRING" else "board_settings_and_other"


def external(rows):
    groups = {k: {} for k in ["board_outline", "regions_keepouts", "holes_cutouts", "non_component_copper",
                              "vias", "pours", "silkscreen", "board_settings_and_other"]}
    for kind in rows.keys() - PART_ROWS - {"NET"}:
        for key, value in rows[kind].items():
            groups[group(kind, value)][f"{kind}/{key}"] = value
    return groups


def verify(before, after, allow, sync, netlist):
    old, new = before["docs"], after["docs"]
    r0, a = unpack(before)
    r1, b = unpack(after)
    issues = []
    others = []
    for key in sorted((old.keys() | new.keys()) - {PCB}):
        x, y = old.get(key, {}), new.get(key, {})
        row = {"uuid": key, "type": (x or y)["kind"], "title": (x or y)["meta"].get("title"),
               "deleted": (x or y)["deleted"], "same": x.get("sha256") == y.get("sha256")}
        if row["type"] in {"PCB", "BOARD", "SCH", "SCH_PAGE"} or not row["same"]:
            row.update(before=x.get("sha256"), after=y.get("sha256"))
        if not row["same"]:
            issues.append(f"非目标文档改变 {row['type']} {key}")
        others.append(row)
    if set(changed_keys(before["project"], after["project"])) - {"editorVersion"}:
        issues.append("项目描述属性改变")
    ext0, ext1 = external(r0), external(r1)
    groups = {}
    for section in ext0:
        x, y = ext0[section], ext1[section]
        groups[section] = {"count_before": len(x), "count_after": len(y),
                           "sha256_before": digest(x), "sha256_after": digest(y),
                           "changed_records": changed_keys(x, y)}
        if digest(x) != digest(y):
            issues.append(f"板级对象改变 {section}")
    if not ext0["board_outline"]:
        issues.append("没有识别出外形层板框")
    if not FIXED <= a.keys() & b.keys():
        issues.append("固定件缺失")
    common = a.keys() & b.keys()
    new_refs, retired = b.keys() - a.keys(), a.keys() - b.keys()
    reimported = {ref for ref in common if a[ref]["uid"] != b[ref]["uid"]}
    movable = (reimported | new_refs) if sync and allow is None else (allow or set())
    if movable & FIXED or movable - b.keys():
        issues.append(f"移动清单含固定件或不存在的器件 {sorted((movable & FIXED) | (movable - b.keys()))}")
    if not sync and (new_refs or retired or reimported):
        issues.append("纯布局阶段出现器件增删或 Unique ID 变化")
    if sync and (new_refs - movable):
        issues.append(f"新增器件未列入移动清单 {sorted(new_refs - movable)}")
    moves, fixed, net_changes, changed_ids, footprint_changes = {}, {}, {}, [], {}
    for ref in sorted(common):
        x, y = a[ref], b[ref]
        if x["pid"] != y["pid"]:
            changed_ids.append(ref)
        if x["footprint"] != y["footprint"]:
            footprint_changes[ref] = [x["footprint"], y["footprint"]]
        if x["position"] != y["position"]:
            moves[ref] = [x["position"], y["position"]]
            if ref not in movable or x["component"].get("locked"):
                issues.append(f"未授权移动 {ref}")
        if x["pads"] != y["pads"]:
            net_changes[ref] = [x["pads"], y["pads"]]
        # Reimport can legitimately reverse a passive pin assignment or select
        # a new footprint without moving its anchor. Netlist checks cover all
        # parts. The 15 installed, immovable parts also retain pad geometry.
        if ref in FIXED:
            f = {"before": x["position"], "after": y["position"], "primitive_id_changed": x["pid"] != y["pid"],
                 "uid_unchanged": x["uid"] == y["uid"], "pads_unchanged": x["pads"] == y["pads"],
                 "geometry_unchanged": x["pad_geometry"] == y["pad_geometry"],
                 "same_library_pad_records": x["pad_definition"] == y["pad_definition"]}
            fixed[ref] = f
            if not (f["uid_unchanged"] and f["pads_unchanged"] and f["geometry_unchanged"]):
                issues.append(f"固定器件的 Unique ID、焊盘网络或焊盘几何改变 {ref}")
        if not sync:
            fields = set(changed_keys(x["component"], y["component"])) - POS
            if fields or x["pid"] != y["pid"] or x["attributes"] != y["attributes"]:
                issues.append(f"纯布局阶段器件绑定或持久属性改变 {ref} {sorted(fields)}")
        if x["component"].get("locked") != y["component"].get("locked"):
            issues.append(f"锁定状态改变 {ref}")
    if not sync and (r0["NET"] != r1["NET"] or r0["PAD_NET"] != r1["PAD_NET"]):
        issues.append("纯布局阶段网络或焊盘记录改变")
    nets = {json.loads(k)[1] for k in r1["NET"]}
    assigned = {net for part in b.values() for pin, net in part["pads"]}
    if assigned != nets:
        issues.append(f"PCB 网络清单与焊盘不一致 {sorted(assigned ^ nets)}")
    crosscheck = {"performed": netlist is not None}
    if netlist:
        expected, sha = read_netlist(netlist)
        errors = []
        for ref in sorted(b.keys() | expected.keys()):
            if ref not in b or ref not in expected:
                errors.append(f"{ref} 位号缺失或多余")
                continue
            props = expected[ref]["props"]
            pins = {i: v["net"] for i, v in expected[ref]["pinInfoMap"].items()}
            got = b[ref]
            for field, key in [("uid", "Unique ID"), ("footprint", "Footprint"), ("device", "Device")]:
                if got[field] != props[key]:
                    errors.append(f"{ref} {key} 不一致")
            if pins.keys() != {n for n, _ in got["pads"]}:
                errors.append(f"{ref} 引脚编号集合不一致")
            for num, net in got["pads"]:
                if pins.get(num) != net:
                    errors.append(f"{ref}.{num} 原理图 {pins.get(num)}，PCB {net}")
        crosscheck.update(sha256=sha, components=len(expected), logical_pins=sum(len(v["pinInfoMap"]) for v in expected.values()),
                          physical_pads=len(r1["PAD_NET"]), errors=errors)
        if errors:
            issues.append(f"与原理图原生网表存在 {len(errors)} 处差异")
    return {
        "passed": not issues, "issues": issues, "mode": "sync_and_layout" if sync else "layout_only",
        "target": PCB, "files": [{"file": e["file"], "sha256": e["sha256"]} for e in [before, after]],
        "other_docs_count": len(others), "other_docs_changed": [r for r in others if not r["same"]],
        "other_boards_and_pages": [r for r in others if r["type"] in {"BOARD", "PCB", "SCH", "SCH_PAGE"}],
        "board_objects": groups, "fixed": fixed, "allowed": sorted(movable), "position_changes": moves,
        "position_protected": sorted(common - movable),
        "position_fields": ["x_mil", "y_mil", "angle_degrees_mod_360", "layer_id"],
        "native_netlist": crosscheck, "pad_net_changes": net_changes,
        "components_before_after": [len(a), len(b)], "pads_before_after": [len(r0["PAD_NET"]), len(r1["PAD_NET"])],
        "added": sorted(new_refs), "retired": sorted(retired), "changed_unique_ids": sorted(reimported),
        "changed_primitive_ids": changed_ids, "footprint_ref_changes": footprint_changes,
        "note": "Checks exported object scope, fixed positions, pad centers/shapes, and nets. Full library pad record differences are reported separately. No board-fit, clearance, routing or functional test."
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--allow", type=Path)
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--netlist", type=Path, help="Official .enet or netlist response JSON (default local netlist.json for --sync)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    try:
        netlist = args.netlist or (HERE / "netlist.json" if args.sync else None)
        report = verify(read_export(args.before), read_export(args.after),
                        read_moves(args.allow) if args.allow else None, args.sync, netlist)
    except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
        print(json.dumps({"passed": False, "input_error": str(exc)}, ensure_ascii=False))
        print(f"输入异常 {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"范围检查{'通过' if report['passed'] else '未通过'}，非目标文档变化 "
          f"{len(report['other_docs_changed'])}/{report['other_docs_count']}，固定件 {len(report['fixed'])}，"
          f"移动 {len(report['position_changes'])}，增删 {len(report['added'])}/{len(report['retired'])}。", file=sys.stderr)
    n = report["native_netlist"]
    if n["performed"]:
        print(f"网表 {n['components']} 件，{n['logical_pins']} 个逻辑引脚，"
              f"{n['physical_pads']} 个物理焊盘，差异 {len(n['errors'])}。", file=sys.stderr)
    for problem in report["issues"]:
        print(problem, file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
