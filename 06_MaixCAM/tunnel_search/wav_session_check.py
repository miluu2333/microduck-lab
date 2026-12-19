"""Exercise the full WAV -> ASR -> same mission path without motors or microphone."""
import argparse,json
from pathlib import Path
from time import sleep
from desk_session import DeskSession
from console import AudioInbox,recognizer
from sim_field import SimField

class ReplayField(SimField):
    def next_depth(self,port):
        sleep(1) # keep mission live during desktop CPU speech inference
        return super().next_depth(port)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--physics',action='store_true');a.add_argument('--model',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args()
    engine=None
    if args.physics:
        from physical_field import session_engine as engine
    root=Path(__file__).parent/'fixtures/commands_v1'; results=[];desk=DeskSession(args.out,factory=ReplayField,seconds=120,engine=engine);box=AudioInbox(desk,recognizer(args.model),'target',results.append)
    try:
        for wav in ['Yaoyao_red_marker_0_0.wav','Yaoyao_status_0_0.wav','Yaoyao_stop_0_0.wav']:
            box.wav(root/wav);box.worker.join(45)
            if box.worker.is_alive():raise TimeoutError('ASR did not finish in time')
        end=desk.join(4);assert [r['status'] for r in results]==['running','running','stopping'] and end['status']=='cancelled' and end['steps']>0
        assert all(r['id']==end['id'] for r in results)
        if engine:
            m=json.loads((args.out/end['id']/'mission.json').read_text(encoding='utf8'));assert m['settled'] and not m['reason_detail'] and m['source'].startswith('MuJoCo')
        report=dict(backend='physics' if engine else 'grid',source='synthetic TTS / simulated field / local CPU ASR',audio=results,end=end);(args.out/'wav_session.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8');print(end)
    finally:box.text('停止');desk.join()
