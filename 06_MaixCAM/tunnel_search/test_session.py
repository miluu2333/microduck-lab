from tempfile import TemporaryDirectory
from threading import Event
from pathlib import Path
from unittest import TestCase
from sim_field import SimField
from desk_session import DeskSession
from demo import run

class SessionTest(TestCase):
    def test_stop_during_depth_read(self):
        reached=Event(); resume=Event()
        class Slow(SimField):
            def next_depth(self, port):
                if self.steps==2: reached.set(); assert resume.wait(5)
                return super().next_depth(port)
        with TemporaryDirectory() as out:
            desk=DeskSession(Path(out),factory=Slow); start=desk.submit('找红色标志')
            try:
                self.assertTrue(reached.wait(5)); self.assertEqual(desk.submit('查询状态'),start)
                self.assertEqual(desk.submit('寻找红色标志')['status'],'refused'); self.assertEqual(desk.submit('停止')['id'], start['id'])
            finally:resume.set()
            end=desk.join(3); self.assertEqual((end['id'],end['steps'],end['status']),(start['id'],2,'cancelled'))
            self.assertTrue((Path(out)/end['id']/'mission.json').exists())
    def test_status_does_not_move(self):
        r=run('target','查詢狀態');self.assertEqual((r['status'],r['steps'],r['events']),('idle',0,[]))
    def test_expired_session(self):
        with TemporaryDirectory() as out:
            s=DeskSession(Path(out),seconds=1e-10);s.submit('找红色标志');r=s.join(5);self.assertEqual((r['reason'],r['steps']),('deadline',0))
