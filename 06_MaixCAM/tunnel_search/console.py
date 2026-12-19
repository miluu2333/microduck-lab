"""Local-only interactive desktop mission. Type commands or :wav PATH. No motors."""
import argparse, json, queue, threading
from pathlib import Path
from desk_session import DeskSession
from contracts import parse_command
from sim_field import SimField,SCENARIOS
from time import sleep

class PacedField(SimField):
    def next_depth(self, port):
        sleep(.22)  # Simulated time to acquire a view, not hardware latency.
        return super().next_depth(port)

class AudioInbox:
    """Single outstanding PTT recording. Invalidate pending ASR on typed stop."""
    def __init__(self,desk,recognize,scenario,emit):
        self.desk,self.recognize,self.scenario,self.emit=desk,recognize,scenario,emit
        self.lock=threading.Lock();self.generation=0;self.worker=None
    def text(self,text):
        with self.lock:
            try:t=parse_command(text)
            except ValueError:t=None
            if t=='stop':self.generation+=1
            return self.desk.submit(text,self.scenario)
    def wav(self,path):
        with self.lock:
            if self.worker and self.worker.is_alive():return {'status':'audio_busy'}
            gen=self.generation
            def decode():
                try:
                    text=self.recognize(path)
                    with self.lock:
                        result=self.desk.submit(text,self.scenario) if gen==self.generation else {'status':'discarded_after_stop'}
                    self.emit(dict(transcript=text,**result))
                except Exception as exc:self.emit({'status':'audio_fault','reason':str(exc)})
            self.worker=threading.Thread(target=decode);self.worker.start();return {'status':'transcribing'}

def recognizer(model_path):
    from faster_whisper import WhisperModel
    from voice_demo import decode_wav
    model=WhisperModel(str(model_path.resolve(strict=True)),device='cpu',compute_type='int8',cpu_threads=4,local_files_only=True)
    def decode(path):
        pcm=decode_wav(path)
        if abs(pcm).max()<.008:return ''
        segments,_=model.transcribe(pcm,language='zh',beam_size=3,temperature=0,condition_on_previous_text=False)
        return ''.join(s.text for s in segments).strip()
    return decode

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--backend',choices=['grid','physics'],default='grid');p.add_argument('--model',type=Path);p.add_argument('--out',type=Path,default=Path('output/live'));p.add_argument('--scenario',choices=SCENARIOS,default='target');a=p.parse_args()
    def show(value):print(json.dumps(value,ensure_ascii=False),flush=True)
    engine=None
    if a.backend=='physics':
        from physical_field import session_engine
        engine=session_engine
    desk=DeskSession(a.out,factory=PacedField,seconds=120,engine=engine)
    def no_model(path):raise ValueError('supply --model for recorded speech')
    box=AudioInbox(desk,recognizer(a.model) if a.model else no_model,a.scenario,show)
    print('桌面模拟，无硬件。输入：寻找红色标志 / 查询状态 / 停止 / :wav 文件路径 / :quit',flush=True)
    try:
        while True:
            text=input().strip()
            if text==':quit':break
            show(box.wav(Path(text[5:].strip('"'))) if text.startswith(':wav ') else box.text(text))
    except (EOFError,KeyboardInterrupt):pass
    finally:
        box.text('停止');desk.join()
        if box.worker:box.worker.join()
