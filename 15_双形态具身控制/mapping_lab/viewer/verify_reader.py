"""Compare the offline reader with the Python BFS on exactly the exported grids."""
from pathlib import Path
import json, math, sys
import numpy as np

APP=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(APP))
from mapping import _bfs, _inflate, FORMS
from mapping_lab.viewer import build


def read(p):
    return json.loads((APP/p).read_text("utf8"))


def verify():
    result=read("checks/reader.json")
    assert not result["requests"] and not result["errors"]
    assert build.OUT.read_text("utf8")==build.build()
    cases={r["label"]:r for r in result["events"]}
    assert not cases["loss"]["canPlan"] and not cases["unknown-start"]["canPlan"]
    assert cases["corridor"]["unsafe"] and cases["external"]["pointCount"]==12248
    assert cases["outside"]["route"]==cases["blocked"]["route"]==-1
    assert cases["tap-origin"]["route"]==0
    assert all(v["documentWidth"]<=v["width"]+1 for v in cases.values())
    for name,form,strict in [("walk","walk",True),("roll","roll",True),("rim-off","walk",False),("corridor","walk",False)]:
        g=(read("mapping_lab/npz_demo/map.json")["map"] if name=="corridor"
           else read(f"checks/tour/{form}-map.json"))
        a=np.array([list(r) for r in g["grid"]],dtype=int)
        res=g["resolution"]
        def cell(pos):
            x,y=(math.floor((v-o)/res) for v,o in zip(pos,g["origin"]))
            return y,x
        free=a==1
        if strict:
            radius=FORMS[form][0]/res+math.sqrt(2)
            n=math.ceil(radius)
            free &= ~_inflate(np.pad(a==0,n,constant_values=True),radius)[n:-n,n:-n]
        d=_bfs(free,cell(g["pose"]))
        c=cases[name]
        assert c["canPlan"] and c["reachable"]==np.count_nonzero(d>=0)
        assert c["route"]==d.flat[c["target"]]
        if name!="corridor": assert c["route"]==d.max()
        if name=="walk":
            route=read("checks/reader-walk-path.json")
            assert route["read_only"] and route["exclude_unknown_rim"] and not route["sides_unknown"]
            cells=[cell(p) for p in route["centres"]]
            assert cells[0]==cell(g["pose"]) and route["steps"]==len(cells)-1==c["route"]
            assert [int(d[rc]) for rc in cells]==list(range(len(cells)))
            assert all(abs(i-k)+abs(j-l)==1 for (i,j),(k,l) in zip(cells,cells[1:]))
    return len(cases)

if __name__=="__main__":
    print("offline reader passed",verify())
