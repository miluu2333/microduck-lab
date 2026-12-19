"""Audit the saved evidence. Does not start a server, train or rewrite the evidence."""
from pathlib import Path
from urllib.parse import unquote
from collections import Counter
import hashlib
import base64
import json
import math
import re
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from duck_env import speech_path
from brain.get_smol import FILES, DEST, digest
from cloud import VERTEX
import numpy as np


def read(file):
    return json.loads((ROOT/file).read_text(encoding="utf8"))


def check():
    counts={}
    for module in ROOT.glob("*.py"):
        compile(module.read_text("utf8"),str(module),"exec")
    for source in ROOT.rglob("*.md"):
        for url in re.findall(r"\]\(([^)\n]+)\)",source.read_text("utf8")):
            if url.startswith(("http","mailto:","#")):continue
            target=source.parent/unquote(url.split("#")[0])
            assert target.exists(),(source,url)
    for name,sha in FILES.items():
        assert digest(DEST/Path(name).name)==sha, name
    counts["verified_model_files"]=len(FILES)
    for k in ("tests","input-tests"):
        out=(HERE/(k+".log")).read_text("utf8")
        result=re.search(r"Ran (\d+) tests in [\d.]+s\s+OK",out)
        assert result is not None,k
        counts[k]=int(result[1])
    brain=read("brain/physics_replay.json")
    assert len(brain["runs"])==brain["settled"]==brain["successes"]==12
    for file,code in brain["source_sha256"].items():
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==code, file
    assert all(r["settled"] and r["moved"] and not r["fallen"] and not r["zero_input_probe"]["fallen"]
               for r in brain["runs"])
    counts["pc_motion_trials"]=brain["settled"]
    voice=read("voice_lab/checks.json")
    assert voice["transcripts"]["checked"]==96 and not voice["transcripts"]["changed"]
    assert hashlib.sha256((ROOT/"speech.py").read_bytes()).hexdigest()==voice["transcripts"]["speech_sha256"]
    assert [v["command"] for v in voice["pilot"] if v["decoded_wav"]]==["tour","stop"]
    allrows=read("voice_lab/results.json")["rows"]+read("voice_lab/form_results.json")["rows"]
    counts["speech_outcomes"]=dict(Counter(r["outcome"] for r in allrows))
    assert counts["speech_outcomes"]==dict(ok=43,missed=15,rejected=38)
    rerun=read("voice_lab/conditioning/gated.json")["original"]["rows"]
    hints=[r for r in rerun if r["retry"] and r["command"]]
    assert len(hints)==5 and all(r["expected"]==r["command"] for r in hints)
    assert all(not r["command"] for r in rerun if not r["expected"])
    assert hashlib.sha256((ROOT/"voice_lab/line-candidate.wav").read_bytes()).hexdigest() in {r["sha256"] for r in hints}
    counts["speech_confirmation_only"]=len(hints)
    browser=read("checks/browser.json")
    assert not browser["errors"]
    milestones=browser["milestones"]
    assert any(k.get("qr")=="decoded" and k.get("remoteView") for k in milestones)
    assert any("超时" in k["dropped"]["reason"] for k in milestones if "dropped" in k)
    assert any("停止" in k["stopVoice"]["voice"] for k in milestones if "stopVoice" in k)
    assert all(k["documentWidth"]<=k["width"]+1 for k in milestones if "width" in k)
    for form in ("roll","walk"):
        k="ft"+form.title()
        ft=next(t[k] for t in milestones if k in t)
        assert (ft["form"],ft["engine"])==(form,"ft")
    assert any(k["suggestion"]["mode"]=="idle" and "未执行" in k["suggestion"]["voice"] for k in milestones if "suggestion" in k)
    assert any(k["confirmed"]["mode"]=="line" for k in milestones if "confirmed" in k)
    assert any(k["exported"]["points"]>0 and not k["exported"]["paired"] for k in milestones if "exported" in k)
    counts["browser_events"]=len(milestones)
    for name,sha in read("physics/ft_fit/geometry.json")["source_sha256"].items():
        assert hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()==sha,name
    for name,sha in read("physics/ft_fit/equal.json")["sha256"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha,name
    assert re.search(r"Ran 4 tests in [\d.]+s\s+OK",(ROOT/"physics/ft_fit/verification.log").read_text("utf8"))
    counts["ft_geometry_tests"]=4
    counts["arrival_trials"]=0
    for version in ("ft","physics"):
        test=read("checks/arrival-"+version+"-current.json")
        ref=read("checks/arrival-"+version+"-prior.json")
        assert len(test["runs"])==12 and all(r["success"] and not r["fallen"] for r in test["runs"])
        for file,h in test["current_code"].items():
            assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==h,file
        assert test["summary"]["mean_settle_speed"]<ref["summary"]["mean_settle_speed"]
        counts["arrival_trials"]+=len(test["runs"])
    counts["full_missions"]=0
    counts["task_trials"]=0
    for f in ("walk","roll"):
        for e in ("physics","quick","ft"):
            for task in ("goal","mission","explore","line","look"):
                r=read(f"checks/tasks/{e}-{f}-{task}.json")["summary"]
                assert (e,f)==(r["engine"],r["form"]) and r["min_clearance_m"]>(.20 if f=="roll" else .16)
                if task=="line":
                    assert r["laps"]>=1 and r["max_track_error_m"]<.16
                elif task=="look":
                    assert abs(r["marker"][0]-159.5)<15 and abs(r["marker"][1]-119.5)<15
                else:
                    assert {"mission":"已找到红色标志","explore":"可达前沿已探索","goal":"已到达"}[task] in r["reason"]
                counts["task_trials"]+=1
            s=read(f"checks/tour/{e}-{f}.json")["summary"]
            assert (s["engine"],s["form"])==(e,f) and s["success"] and s["distance_home"]<=.16
            counts["full_missions"]+=1
        s=read(f"checks/tour/physics-{f}-demo.json")["summary"]
        assert s["success"] and s["laps"]==1
        result=read(f"checks/tour/{f}-browser.json")
        end=result["end"]
        assert result["pass"] and not result["errors"] and "已识别" in end["voice"]
        assert end["cmd"]==[0.,0.] and end["mode"]=="idle" and abs(end["measure"])<=.045
        assert math.hypot(*end["position"][:2])<.16
        assert {x["phase"][0] for x in result["trace"] if x["phase"]}==set("12345")
        ply=(HERE/"tour"/(f+".ply")).read_bytes()
        header,body=ply.split(b"end_header\n",1)
        n=int(re.search(rb"element vertex (\d+)",header)[1])
        assert n==end["points"] and len(body)==n*15
        vertices=np.frombuffer(body,VERTEX)
        assert np.isfinite(vertices["xyz"]).all()
        assert np.abs(vertices["xyz"]).max()<3.
        grid=read(f"checks/tour/{f}-map.json")
        assert len(grid["grid"])==120 and all(len(r)==120 for r in grid["grid"])
        counts[f+"_browser_vertices"]=n
        counts["full_missions"]+=2
        mobile=read(f"checks/tour/ft-ui/{f}-browser.json")
        end=mobile["end"]
        assert mobile["pass"] and not mobile["errors"] and end["engine"]=="ft" and end["form"]==f
        assert end["mode"]=="idle" and end["cmd"]==[0,0] and abs(end["measure"])<.045
        assert "已识别" in end["voice"] and end["laps"]==1 and math.hypot(*end["position"][:2])<=.16
        assert {x["phase"][0] for x in mobile["trace"] if x["phase"]}==set("12345")
        html=(HERE/"tour"/"ft-ui"/(f+"-review.html")).read_text("utf8")
        assert "/api/command" not in html and "X-Duck-Key" not in html
        capture=json.loads(html.split('id="samples">',1)[1].split('</script>',1)[0])
        assert list(capture)==[f]
        assert capture[f]["data"]==read(f"checks/tour/ft-ui/{f}-map.json")
        ply=(HERE/"tour"/"ft-ui"/(f+".ply")).read_bytes()
        assert ply==base64.b64decode(capture[f]["cloud"],validate=True)
        assert len(ply.split(b"end_header\n",1)[1])==15*end["points"]
        counts[f+"_ft_mobile_vertices"]=end["points"]
        counts["full_missions"]+=1
    timing=read("checks/timing.json")
    for file,sha in timing["source"].items():
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==sha,file
    ts=[t["summary"] for t in timing["runs"]]
    assert len(ts)==6 and {(t["form"],t["minimum_steps"]) for t in ts}=={(f,n) for f in ("walk","roll") for n in (1,3,5)}
    assert all(t["success"] and t["engine"]=="ft" and not t["fallen"] and min(t["returned_steps"])>=t["minimum_steps"]
               and t["post_max_drift"]<.035 and t["post_2s_error"]<=.16 for t in ts)
    counts["timing_trials"]=len(ts)
    counts["timing_max_2s_drift_mm"]=round(max(t["post_max_drift"] for t in ts)*1000,2)
    from mapping_lab.viewer.verify_reader import verify as verify_reader
    counts["offline_map_checks"]=verify_reader()
    speech_path()
    import av
    with av.open(str(ROOT/"双形态巡检.mp4")) as video:
        stream=video.streams.video[0]
        assert (stream.width,stream.height)==(1536,864) and stream.average_rate==20
        n=sum(1 for _ in video.decode(stream))
        assert n==stream.frames and n>300
        counts["decoded_video_frames"]=n
        counts["video_seconds"]=n/20
    from checks.pack_demo import check as verify_bundle
    counts["offline_demo"]=verify_bundle()
    return counts


if __name__=="__main__":
    print(json.dumps(check(),ensure_ascii=False,indent=2))
