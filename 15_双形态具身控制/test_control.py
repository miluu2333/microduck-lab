"""Control ownership, sensor feedback, cancellation, and loopback service tests."""
from concurrent.futures import Future
import http.client
import json
import math
import secrets
import threading
import time
import unittest
from unittest.mock import patch

from pilot import Pilot
from server import UiServer, Hub
from cloud import Cloud, VERTEX
from plant import FastPlant
import arena
from senses import line, Gimbal
from speech import parse, Recognizer
from mini_vla import predict
import numpy as np
import cv2


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.now = time.monotonic()
        self.p = Pilot()
        self.addCleanup(self.p.close)
        self.seq = 0

    def send(self, op, **kw):
        self.seq += 1
        msg=dict(op=op, epoch=self.p.epoch, stamp=self.now, client="client_a",seq=self.seq)
        msg.update(kw)
        self.p.command(msg,self.now)

    def step(self, count):
        for _ in range(count):
            self.p.tick(self.now)
            self.now += .02

    def test_world_id_changes_only_on_successful_reset(self):
        first = self.p.snapshot()["world_id"]
        self.send("start",mode="manual")
        with self.assertRaises(ValueError):
            self.send("reset",form="roll")
        self.send("stop")
        self.assertEqual(first,self.p.snapshot()["world_id"])
        self.send("reset")
        self.assertGreater(self.p.snapshot()["world_id"],first)

    def test_ft_retain_physical_direction_limits(self):
        self.send("reset",engine="ft",form="walk")
        self.send("start",mode="manual")
        self.send("drive",vx=-.12,wz=.12)
        self.assertEqual(self.p.snapshot()["cmd"],[0.,0.])
        self.assertIn("未标定",self.p.reason)
        self.send("stop")
        self.send("reset",engine="ft",form="roll")
        self.send("start",mode="manual")
        self.send("drive",vx=-.12,wz=0)
        self.assertAlmostEqual(self.p.v,-.12)
        self.assertAlmostEqual(self.p.mapper.tracking_margin,.14)

    def test_ft_first_survey_preserves_unknown_and_sweeps(self):
        self.send("reset",engine="ft",form="walk")
        self.send("start",mode="explore")
        self.step(1)
        self.assertEqual(self.p.w,.45)
        self.p.mapper._scan=math.pi/4
        self.p._nav(self.p.robot.state())
        self.assertAlmostEqual(self.p.pan,.08)
        self.assertGreater(np.count_nonzero(self.p.mapper.odds==0),1000)
        self.p.mapper._ready=False
        self.p._nav(self.p.robot.state())
        self.assertEqual((self.p.v,self.p.w,self.p.pan),(0.,0.,0.))

    def test_manual_stale_owner_lease(self):
        self.send("start",mode="manual")
        old = self.p.epoch
        self.send("drive",vx=.18,wz=-.22)
        with self.assertRaises(ValueError):
            self.send("drive",seq=self.seq,vx=.1,wz=.3)
        with self.assertRaises(ValueError):
            self.send("keep",client="client_b")
        self.step(8)
        self.assertGreater(self.p.robot.x,0)
        self.assertLess(self.p.robot.yaw,0)
        self.send("keep")
        self.step(7)
        self.assertEqual("idle",self.p.mode)
        self.assertEqual((self.p.v,self.p.w),(0.,0.))
        with self.assertRaises(ValueError):
            self.send("drive",epoch=old,vx=.16,wz=.12)

    def test_stop_can_preempt_all_sessions(self):
        self.send("start",mode="explore")
        self.step(4)
        self.send("stop",client="client_b")
        self.assertEqual(self.p.mode,"idle")
        self.send("start",mode="look",client="client_b")
        self.now+=1.36
        self.p.tick(self.now)
        self.assertEqual(self.p.mode,"idle")
        self.assertIn("超时",self.p.reason)

    def test_decoded_stop_survives_slow_speech_inference(self):
        self.send("start",mode="tour")
        self.now += 3.0
        self.send("voice",text="停止")
        self.assertEqual((self.p.mode,self.p.v,self.p.w),("idle",0.,0.))
        self.send("start",mode="manual")
        self.now += 3.0
        with self.assertRaises(ValueError):
            self.send("voice",text="向前走")
        self.assertEqual(self.p.mode,"idle")

    def test_move_cannot_change_form_while_active(self):
        self.send("start",mode="line")
        with self.assertRaises(ValueError):
            self.send("reset",form="roll")
        self.send("stop")
        self.send("voice",text="切换到滑行")
        self.assertEqual("roll",self.p.form)
        self.assertIsInstance(self.p.robot,FastPlant)

    def test_invalid_inputs(self):
        for args in (dict(mode="test"),dict(mode="goal",x=1.,y=float("nan")),
                     dict(mode="line", stamp=self.now-2),dict(mode="line",stamp=self.now+3),
                     dict(mode="manual",seq=True)):
            with self.assertRaises(ValueError):
                self.send("start",**args)
        self.assertEqual(self.p.mode,"idle")
        self.send("start",mode="manual")
        for v in (False,float("nan"),float("inf"),"1",None):
            with self.assertRaises(ValueError):
                self.send("drive",vx=v,wz=0.)
        self.assertEqual((0,0),(self.p.v,self.p.w))

    def test_manual_turn_limit(self):
        self.send("start",mode="manual")
        for _ in range(42):
            if not self.p.owner:
                break
            self.send("drive",vx=0.,wz=-.4)
            self.step(5)
        self.assertEqual(self.p.mode,"idle")
        self.assertIn("4 秒",self.p.reason)

    def test_no_reverse_in_rear_envelope(self):
        self.p.reset("quick","roll")
        self.p.robot.x=-1.40
        self.send("start",mode="manual")
        self.send("drive",vx=-.15,wz=0.)
        self.step(1)
        self.assertEqual(self.p.mode,"idle")
        self.assertIn("后方",self.p.reason)

    def test_short_voice_and_full_sentence(self):
        self.send("voice",text="向前走。")
        self.step(60)
        self.assertEqual(self.p.mode,"idle")
        self.assertGreater(self.p.robot.x,.05)
        for text in ("不要前进", "打开云台再向前", "左转还是右转", "开始训练","停止以后向左转","请解释寻找红色标志"):
            with self.assertRaises(ValueError):
                parse(text)
        self.assertEqual("tour",parse("執行綜合任務"))
        self.assertEqual("stop",parse("停止探索"))
        self.assertRaises(ValueError, Recognizer.samples, b"")

    def test_rolling_voice_moves_and_settles(self):
        p = self.p
        p.reset("physics","roll")
        self.send("voice",text="向前走")
        for _ in range(10):
            self.step(15)
            if p.paused:
                break
            self.send("keep")
        self.assertTrue(p.paused)
        self.assertGreater(p.robot.state()["x"],.06)
        self.assertLess(abs(p.robot.state()["vx"]),.03)

    def test_tour_requires_start_and_cancels(self):
        self.send("voice",text="执行综合任务")
        self.assertEqual("lap",self.p.tour.phase)
        self.step(35)
        self.send("stop")
        self.assertIsNone(self.p.tour)
        with self.assertRaises(ValueError):
            self.send("start",mode="tour")
        self.send("reset")
        self.send("start",mode="tour")
        self.assertEqual("line",self.p.mode)

    def test_vision_loss(self):
        self.send("start",mode="line")
        self.step(12)
        self.assertGreater(self.p.v,0)
        with patch("arena.camera",return_value=np.zeros((240,320,3),dtype=np.uint8)):
            self.step(4)
            self.assertEqual(self.p.v,0.)
            self.step(30)
        self.assertIn("丢线",self.p.reason)
        self.assertEqual(self.p.mode,"idle")

    def test_no_stale_inference_after_stop(self):
        self.send("start",mode="brain",provider="rule",prompt="左转")
        self.step(1)
        pending=self.p.pending
        self.assertIsNotNone(pending)
        self.send("stop")
        pending[2].result(timeout=3)
        self.step(1)
        self.assertEqual(self.p.mode,"idle")
        self.assertEqual(self.p.w,0.)

    def test_bad_or_late_model_action(self):
        self.send("start",mode="brain",provider="rule",prompt="左转")
        for ttl,value in ((0,.2),(999,.2),(2000,.1),(150,float("nan"))):
            fut=Future()
            stamp=self.now-2 if ttl==999 else self.now-.01
            fut.set_result((dict(reason="test",ttl_ms=ttl,vx=value,wz=0.),stamp+.005))
            self.p.pending=self.p.epoch,stamp,fut
            self.p._poll_brain(self.now)
            self.assertEqual(self.p.v,0.)
        self.assertEqual(self.p.mode,"idle")


class VisionTests(unittest.TestCase):
    def test_line_edges_and_turn(self):
        for sign in (1,-1):
            cmd=line(arena.camera(.05,sign*.065,0,0,-.24),0,-.24,"walk")
            self.assertTrue(cmd["ok"])
            self.assertLess(sign*cmd["wz"],0)
        bad=np.zeros((240,320,3),np.uint8)
        bad[:,:170,:]=255
        self.assertFalse(line(bad,0,-.24,"walk")["ok"])

    def test_head_recenters(self):
        g=Gimbal()
        img=arena.camera(0,0,0)
        first=g.lock(img,100.)
        self.assertGreater(first["pan"],0.)
        self.assertGreater(first["tilt"],0.)
        lost=g.lock(img*0,102.)
        self.assertEqual((lost["pan"],lost["tilt"]),(0.,0.))

    def test_tof_and_cloud(self):
        z=arena.tof100(0,0,0)
        rgb=arena.camera(0,0,0)
        c=Cloud()
        self.assertEqual(z.dtype,np.uint16)
        self.assertEqual(int(z[49,49]),2400)
        c.add(z,rgb,0,0,0)
        c.add(z,rgb,0,0,0)
        header,body=c.ply().split(b"end_header\n",1)
        p=np.frombuffer(body,dtype=VERTEX)
        self.assertIn(("element vertex %s"%len(p)).encode(),header)
        self.assertGreater(len(p),800)
        self.assertLessEqual(p["xyz"][:,0].max(),2.401)
        c.clear()
        c.add(np.full_like(z,65535),rgb,0,0,0)
        self.assertFalse(c.cells)

    def test_vla_colour_and_stop(self):
        image=arena.camera(0,0,0)
        for form in ("walk","roll"):
            red=predict("寻找红色标志并靠近后停稳",image,form,{})
            self.assertGreater(red["wz"],0.)
            self.assertGreater(red["vx"],0.)
            blue=predict("寻找蓝色标志并靠近后停稳",image,form,{})
            self.assertEqual(blue["vx"],0.)
            self.assertEqual(0.,predict("停止",image,form,{})["wz"])
            self.assertRaises(ValueError,predict,"不要靠近红色标志",image,form,{})


class LoopbackTests(unittest.TestCase):
    def setUp(self):
        self.hub=Hub("quick","walk")
        self.hub.start()
        self.addCleanup(self.hub.close)
        self.key=secrets.token_urlsafe(24)
        self.ip="127.0.0.1"
        self.phone=UiServer(self.hub,"127.0.0.2",0,self.key)
        self.target="http://127.0.0.2:"+str(self.phone.server_port)
        self.local=UiServer(self.hub,self.ip,0,self.key,self.target)
        for service in (self.local,self.phone):
            threading.Thread(target=service.serve_forever,daemon=True).start()
            self.addCleanup(service.server_close)
            self.addCleanup(service.shutdown)

    def call(self,server,route,body=None,key=True):
        con=http.client.HTTPConnection(*server.server_address,timeout=4.)
        con.request("GET" if body is None else "POST",route,
                    None if body is None else json.dumps(body).encode(),
                    {"X-Duck-Key":self.key} if key else {})
        r=con.getresponse()
        data=r.read()
        con.close()
        if r.headers.get("Content-Type","").startswith("application/json"):
            data=json.loads(data)
        return r.status,data

    def test_portable_map_only_when_paused(self):
        self.assertEqual(self.call(self.phone,"/api/review.html",key=False)[0],403)
        code,html=self.call(self.phone,"/api/review.html")
        self.assertEqual(code,200)
        self.assertNotIn(self.key.encode(),html)
        self.assertNotIn(b"/api/command",html)
        self.assertIn(b'MicroDuck-ToF-1',html)
        self.assertNotIn(b'data-sample="roll"',html)
        s=self.call(self.phone,"/api/state")[1]
        msg=dict(op="start",mode="line",client="test_reader",epoch=s["epoch"],seq=1,stamp=s["stamp"])
        self.assertEqual(self.call(self.phone,"/api/command",msg)[0],200)
        self.assertEqual(self.call(self.phone,"/api/review.html")[0],409)
        self.assertEqual(self.call(self.phone,"/api/command",{"op":"stop"})[0],200)
        record,pts=self.hub.export_map()
        self.assertNotIn("owner",record)
        self.assertEqual(record["engine"],"quick")
        self.assertIn(b"element vertex",pts)
        self.assertGreater(len(record["trace"]),0)

    def test_pair_and_drive(self):
        self.assertEqual(self.call(self.phone,"/api/state",key=False)[0],403)
        self.assertEqual(self.call(self.phone,"/api/local",key=False)[0],403)
        code,png=self.call(self.local,"/api/qr.png")
        self.assertEqual(code,200)
        image=cv2.imdecode(np.frombuffer(png,np.uint8),cv2.IMREAD_GRAYSCALE)
        decoded=cv2.QRCodeDetector().detectAndDecode(image)[0]
        self.assertTrue(secrets.compare_digest(decoded,self.target+"/#"+self.key))
        for i,(op,opts) in enumerate([("start",{"mode":"manual"}),("drive",{"wz":-.5,"vx":.16})]):
            s=self.call(self.phone,"/api/state")[1]
            data=dict(op=op,client="test_client",epoch=s["epoch"],seq=i+1,stamp=s["stamp"],**opts)
            code,response=self.call(self.phone,"/api/command",data)
            self.assertEqual(code,200)
            self.assertEqual(response["mode"],"manual")
        end=time.monotonic()+2
        while time.monotonic()<end:
            s=self.call(self.local,"/api/state")[1]
            if s["mode"]=="idle":break
            time.sleep(.05)
        self.assertEqual(s["cmd"],[0.,0.])
        self.assertGreater(s["pose"]["x"],0.)
        self.assertEqual(self.call(self.phone,"/api/command",data)[0],409)
        self.assertEqual(self.call(self.phone,"/api/command",dict(op="stop"))[0],200)
        self.assertTrue(self.call(self.phone,"/api/cloud.ply")[1].startswith(b"ply\n"))
        self.assertEqual(self.call(self.phone,"/api/exit",dict(op="exit"))[0],404)
        self.assertTrue(self.hub.thread.is_alive())
        self.assertEqual(self.call(self.local,"/api/exit",dict(op="exit"))[0],200)


if __name__=="__main__":
    unittest.main()

