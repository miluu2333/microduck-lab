"""Only the synthetic board bound to 127.0.0.1 is reached by these tests."""
import csv
import os
import json
from pathlib import Path
import socket
import subprocess
import sys
import unittest
from unittest.mock import patch

LAB=Path(__file__).resolve().parent
sys.path.insert(0,str(LAB.parent))
import duck_env
import tof_input
from duckvis.pipeline import Pipeline

REC=duck_env.DEEP/"out"/"rec_syn.npz"


class InputTests(unittest.TestCase):
    def check(self, folder, *argv, ok=True):
        out=LAB/folder
        result=tof_input.main([*argv,"--out",str(out)])
        data=json.loads((out/"map.json").read_text(encoding='utf-8'))
        self.assertEqual(result,0 if ok else 2,data["quality"])
        self.assertFalse(data["quality"]["uses_ground_truth"])
        self.assertEqual(data["quality"]["mode"],"read_only")
        self.assertFalse(any(k in data["map"] for k in ("vx","vy","wz")))
        self.assertTrue((out/"overview.png").read_bytes().startswith(b'\x89PNG'))
        self.assertTrue((out/"surface.ply").read_bytes().startswith(b'ply'))
        report=(out/"review.html").read_text("utf8")
        self.assertIn('id="samples"',report)
        self.assertNotIn("/api/command",report)
        self.assertIn(data["quality"]["quality"],report)
        with (out/"trajectory.csv").open(encoding="utf-8") as fp:
            self.assertEqual(len(list(csv.DictReader(fp))),data["quality"]["accepted"])
        if ok:
            self.assertGreater(data["quality"]["vertices"],0)
            self.assertGreater(data["quality"]["matched_pairs"],0)
            self.assertGreater(len(data["map"]["path"]),1)
        else:
            self.assertFalse(data["map"]["path"])
            self.assertTrue(data["quality"]["error"])
        return data

    def test_replay(self):
        self.check("npz_demo","--recording",str(REC),"--frames","80","--goal","0.6","0")

    def test_loss_disables_route(self):
        original=Pipeline.step
        def injected_loss(pipe,frame):
            self.assertIsNone(frame.gt_pose)
            result=original(pipe,frame)
            if frame.seq==2:
                result.icp.ok=False
            return result
        with patch.object(Pipeline,"step",injected_loss):
            data=self.check("loss_demo","--recording",str(REC),"--frames","5",ok=False)
        self.assertEqual(data["quality"]["icp_lost"],1)
        self.assertEqual(data["quality"]["accepted"],2)

    def test_single_frame_disables_route(self):
        self.check("single_frame","--recording",str(REC),"--frames","1",ok=False)

    def test_disallow_unspecified_or_public(self):
        for host in ("0.0.0.0","1.1.1.1","localhost","::1"):
            with self.assertRaises(tof_input.argparse.ArgumentTypeError):
                tof_input.local_address(host)

    def test_loopback(self):
        self.loopback(20,"loopback_demo",True)

    def test_loopback_low_rate(self):
        self.loopback(10,"loopback_low_rate",False)

    def loopback(self,fps,folder,ok):
        host="127.0.0.1"
        with socket.socket() as sock:
            sock.bind((host,0))
            port=str(sock.getsockname()[1])
        board=duck_env.DEEP/"tools"/"fake_board.py"
        with subprocess.Popen([sys.executable,"-u","-B",str(board),"--host",host,"--port",port,
                               "--frames","40","--fps",str(fps)],stdout=subprocess.PIPE,text=True,
                               env=dict(os.environ,PYTHONPATH=os.pathsep.join(sys.path)),
                               creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as child:
            try:
                self.assertIn(host+":"+port,child.stdout.readline())
                data=self.check(folder,"--host",host,"--port",port,"--form","roll",
                                "--frames","40",ok=ok)
                if ok:
                    self.assertEqual(data["quality"]["accepted"],40)
                else:
                    self.assertGreater(data["quality"]["icp_lost"],0)
                self.assertEqual(child.wait(timeout=8),0)
            finally:
                if child.poll() is None:
                    child.terminate()


if __name__=="__main__":
    unittest.main(verbosity=2)

