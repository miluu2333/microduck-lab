"""Frozen-weights false acceptance check on previously unused phrases."""
import argparse,json
from command_bench import ROOT,predict,np
from contracts import parse_command
from voice_demo import decode_wav
from faster_whisper import WhisperModel
from pathlib import Path
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    root=ROOT/'fixtures/challenge_v1'; rows=json.loads((root/'manifest.json').read_text(encoding='utf-8-sig'))
    asr=WhisperModel(str(a.model.resolve(strict=True)),device='cpu',compute_type='int8',cpu_threads=4,local_files_only=True)
    with np.load(a.out/'commands_v1.npz') as candidate:
        for r in rows:
            wav=root/r['file'];r['kernel']=predict(candidate,wav);segments,_=asr.transcribe(decode_wav(wav),language='zh',beam_size=3,temperature=0,condition_on_previous_text=False);r['transcript']=''.join(s.text for s in segments).strip()
            try:r['whisper']=parse_command(r['transcript'])
            except ValueError:r['whisper']='reject'
    result={'false_accepts':{name:sum(r[name]!='reject' for r in rows) for name in ('kernel','whisper')},'n':len(rows),'rows':rows};(a.out/'challenge.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print(result['false_accepts'])
