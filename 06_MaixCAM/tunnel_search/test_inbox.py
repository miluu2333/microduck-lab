from pathlib import Path
from threading import Event
from tempfile import TemporaryDirectory
from unittest import TestCase
from console import AudioInbox
from desk_session import DeskSession
class InboxTest(TestCase):
    def test_stop_invalidates_queued_start(self):
        decode,release=Event(),Event();results=[]
        def recog(path):
            decode.set();assert release.wait(5);return '寻找红色标志'
        with TemporaryDirectory() as out:
            desk=DeskSession(Path(out));box=AudioInbox(desk,recog,'target',results.append)
            box.wav(None);self.assertTrue(decode.wait(5));self.assertEqual(box.wav(None)['status'],'audio_busy')
            box.text('停止');release.set();box.worker.join(5);self.assertEqual(results[0]['status'],'discarded_after_stop');self.assertEqual(desk.join()['status'],'idle')
