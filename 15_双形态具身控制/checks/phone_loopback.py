"""Phone from decoded temporary QR, PC automatic pairing, loopback-only transport."""
from pathlib import Path
import os
import secrets
import subprocess
import sys
import threading
import json
import http.client
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from duck_env import HERE
from server import Hub, UiServer
import cv2
import numpy as np


def main():
    tour="--ft-tour" in sys.argv
    key=secrets.token_urlsafe(24)
    hub=Hub("physics","walk")
    hub.start()
    with UiServer(hub,"127.0.0.2",0,key) as phone:
        target=f"http://127.0.0.2:{phone.server_port}"
        with UiServer(hub,"127.0.0.1",0,key,target) as desktop:
            servers=(desktop,phone)
            try:
                for srv in servers:
                    threading.Thread(target=srv.serve_forever,daemon=True).start()
                c=http.client.HTTPConnection(*desktop.server_address,timeout=5.)
                c.request("GET","/api/qr.png",headers={"X-Duck-Key":key})
                response=c.getresponse()
                png=response.read()
                c.close()
                assert response.status==200
                image=cv2.imdecode(np.frombuffer(png,np.uint8),cv2.IMREAD_GRAYSCALE)
                url=cv2.QRCodeDetector().detectAndDecode(image)[0]
                assert secrets.compare_digest(url,target+"/#"+key)
                env=dict(os.environ, DUCK_PORT=str(desktop.server_port),DUCK_MOBILE=url)
                test="checks/browser.cjs"
                if tour:
                    test="checks/tour_ui.cjs"
                    env["DUCK_FT"]="1"
                task=subprocess.run(["node",test],env=env,cwd=HERE,timeout=540 if tour else 150,
                                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                msg=task.stdout.decode("utf8","replace").replace(key,"[ephemeral]")
                (HERE/("checks/ft-browser.log" if tour else "checks/browser.log")).write_text(msg,encoding="utf8")
                print(msg[-1250:])
                if task.returncode:
                    raise SystemExit(task.returncode)
            finally:
                for srv in servers:srv.shutdown()
                hub.close()


if __name__=="__main__":
    main()

