"""Windows double-click entry. Reopening the same launcher reuses its local console."""
import http.client
from pathlib import Path
import sys
import webbrowser


def running(port):
    c=http.client.HTTPConnection("127.0.0.1",port,timeout=1.8)
    try:
        c.request("GET","/duck.svg")
        r=c.getresponse()
        return r.status==200 and r.read(4096)==(Path(__file__).resolve().parent/"web"/"duck.svg").read_bytes()
    except (OSError,http.client.HTTPException):
        return False
    finally:
        c.close()


if __name__ == "__main__":
    mobile="--phone" in sys.argv
    port=8867 if mobile else 8866
    smoke="--check" in sys.argv
    if not smoke and running(port):
        webbrowser.open(f"http://127.0.0.1:{port}")
    elif smoke:
        from pilot import Pilot
        p=Pilot("physics","roll" if mobile else "walk")
        try:
            p.robot.render(640,400)
            if not p.availability["rua"]["fusion_available"]:
                raise RuntimeError("本机推理模型未齐备")
            print("OK",p.form, "MuJoCo, ONNX, SmolVLM assets, microphone model",bool(p.recognizer.path))
        finally:
            p.close()
    else:
        from server import main
        sys.argv += ["--port",str(port),"--open"]
        main()

