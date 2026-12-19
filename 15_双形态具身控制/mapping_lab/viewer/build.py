"""Build the offline reader from existing recorded maps. No HTTP / motion code."""
from pathlib import Path
import base64
import json

HERE = Path(__file__).resolve().parent
APP = HERE.parents[1]
OUT = APP / "离线地图.html"

def samples():
    data={}
    for name in ("walk","roll","corridor"):
        if name=="corridor":
            directory=HERE.parent/"npz_demo"
            grid=directory/"map.json"
            cloud=directory/"surface.ply"
        else:
            directory=APP/"checks"/"tour"
            grid=directory/(name+"-map.json")
            cloud=directory/(name+".ply")
        data[name]=dict(data=json.loads(grid.read_text("utf8")),
                        cloud=base64.b64encode(cloud.read_bytes()).decode("ascii"))
    return data

def build(bundle=None):
    html=(HERE/"reader.html").read_text("utf8")
    for key,src in {"ICON":APP/"web"/"duck.svg","CSS":HERE/"reader.css","SCRIPT":HERE/"reader.js"}.items():
        html=html.replace("%%"+key+"%%",src.read_text("utf8"))
    if bundle is not None:
        tabs=html.index('<button data-sample="walk">')
        end=html.index('</div>',tabs)
        form=next(iter(bundle))
        title={"roll":"本次轮滑","walk":"本次步行"}[form]
        html=html[:tabs]+'<button data-sample="'+form+'">'+title+'</button>'+html[end:]
    encoded=json.dumps(bundle if bundle is not None else samples(),ensure_ascii=False,separators=(",",":"),allow_nan=False)
    html=html.replace("%%SAMPLES%%",encoded.replace("<",r"\u003c"))
    assert "%%" not in html
    return html

def capture(record,ply,trace=None):
    """One portable record, including quality flags, without any live session data."""
    form=record["form"] if "form" in record else record["quality"]["form"]
    if trace is not None:
        record={**record,"map":{**record["map"],"trace":trace}}
    encoded=base64.b64encode(ply).decode("ascii") if ply else None
    return build({form:{"data":record,"cloud":encoded}})


if __name__=="__main__":
    OUT.write_text(build(),encoding="utf8",newline="\n")
    print(OUT,OUT.stat().st_size,"bytes")
