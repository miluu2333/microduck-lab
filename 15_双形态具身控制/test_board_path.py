"""No socket or hardware is created. Exercise the shipped MaixCAM app's data path."""
from collections import deque
import json
from threading import Lock
from unittest.mock import patch
import unittest

import duck_env
from cockpit_ports import Ports
from live_modes import LiveModes
from gait_input import GaitInput
from locomotion import Locomotion
from pc_brain import Brain
from senses import Gimbal
import arena
import cv2
import numpy as np


class MemoryPacket:
    def __init__(self):
        self.sent = False
        self.inbox = deque()

    def sendto(self, data, destination):
        if destination != "in-memory":
            raise AssertionError("a test must never transmit outside process memory")
        self.inbox.append(data)

    def recv(self, size):
        if not self.inbox:
            raise BlockingIOError
        return self.inbox.popleft()

    def is_set(self):
        return self.sent

    def wait(self, delay):
        self.sent = True


class AppContract(unittest.TestCase):
    def setUp(self):
        self.now = 5.
        self.timer = patch("time.monotonic",side_effect=lambda:self.now)
        self.timer.start()
        self.addCleanup(self.timer.stop)
        # Skip constructors that would bind ports, open a camera or start worker threads.
        self.app = a = object.__new__(LiveModes)
        a.mode="vla"
        a.lock=Lock()
        a.ports=Ports(clock=lambda:self.now)
        a.session=a.ports.select(a.mode)
        a.output_path="in-memory"
        a.socket=a.close_event=MemoryPacket()
        a.latest=deque()
        self.gait=g=object.__new__(GaitInput)
        g.ttl=.12
        g.last_stamp=-1.
        g.socket=a.socket
        self.obs=[0.]*61

    def publish(self, form, provider, idx=1):
        cap=self.now
        jpeg=arena.jpg(arena.camera(0,0,0))
        self.app.latest.append((self.app.session,idx,cap,jpeg))
        session,frame,taken,photo=self.app.frame()
        rgb=cv2.imdecode(np.frombuffer(photo,dtype=np.uint8),cv2.IMREAD_COLOR)[:,:,::-1].copy()
        self.now+=.012
        b=Brain(clock=lambda:self.now)
        state=dict(frame_id=frame,session=session,captured_at=taken,obstacle_m=1.83)
        intent=b.infer(provider,"寻找红色标志并靠近后停稳",rgb,form,state)
        self.assertTrue(intent["ok"])
        # Both endpoints have one shared, explicit test clock. The app consumes
        # the TTL measured from original capture, not the returned residual.
        lifetime=min(1000,int(1000*(self.now-taken)+intent["ttl_ms"]))
        data=dict(session=session,frame=frame,seq=idx,vx=intent["vx"],wz=intent["wz"],ttl_ms=lifetime)
        data=json.loads(json.dumps(data,allow_nan=False))
        self.assertTrue(self.app.submit("/intent",data,self.now))
        self.app.socket.sent=False
        self.app._output_loop()
        msg=json.loads(self.app.socket.inbox[0])
        command=self.gait.apply_velstand(self.obs)
        self.assertAlmostEqual(msg["twist_until"],cap+lifetime/1000)
        self.assertEqual(self.obs[48:51],[data["vx"],0.,data["wz"]])
        self.assertGreater(self.obs[50],0)
        return data, command

    def test_three_local_intents_into_61d_then_expire(self):
        for i,provider in enumerate(("rule","vla","rua"),start=1):
            self.publish("walk",provider,i)
            self.now+=.13
            self.gait.apply_velstand(self.obs)
            self.assertEqual([0.,0.,0.],self.obs[48:51])

    def test_session_and_sequence(self):
        data,_=self.publish("walk","vla")
        self.assertFalse(self.app.submit("/intent",data,self.now))
        self.app.session=self.app.ports.select("vla")
        self.assertFalse(self.app.submit("/intent",dict(data,seq=2),self.now))

    def test_expired_packet_does_not_rearm(self):
        data,_=self.publish("walk","rua")
        self.now+=1.1
        self.assertFalse(self.app.submit("/intent",dict(data,seq=2),self.now))
        self.gait.apply_velstand(self.obs)
        self.assertEqual([0.,0.,0.],self.obs[48:51])

    def test_roller_adapts_body_intent_before_onnx(self):
        _,command=self.publish("roll","vla")
        plant=Locomotion("roll")
        self.addCleanup(plant.close)
        for _ in range(3):
            plant.step(command.twist.vx,command.twist.vy,command.twist.wz)
        self.assertEqual(tuple(plant.obs.shape),(1,61))
        self.assertNotAlmostEqual(float(plant.obs[0,50]),self.obs[50],places=3)
        self.assertGreater(plant.obs[0,48],0.)
        self.assertEqual(plant.last.size,14)

    def test_joystick_release_and_stop(self):
        a=self.app
        a.mode="remote"
        a.session=a.ports.select(a.mode)
        a.mobile_owner=None
        a.mobile_deadline=0.
        a.remote_locked=False
        data=dict(session=a.session,seq=1,held=True,forward=.6,turn=.35)
        self.assertTrue(a.submit("/remote",data,self.now))
        c,_=a.ports.sample_output()
        self.assertGreater(c.twist.vx,0.)
        self.assertGreater(c.twist.wz,0.)
        self.assertTrue(a.submit("/remote",dict(data,seq=2,held=False),self.now))
        self.assertEqual(a.ports.sample_output()[0].twist.vx,0.)
        self.assertTrue(a.submit("/remote/stop",data,self.now))
        self.assertFalse(a.submit("/remote",dict(data,seq=3),self.now))


if __name__=="__main__":
    unittest.main()

