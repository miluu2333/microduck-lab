"""Synthetic Mandarin command benchmark. Candidate is NOT a motor authorization."""
import argparse, hashlib, json, wave
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'fixtures/commands_v1'
LABELS = ['reject', 'red_marker', 'status', 'stop']

def features(path):
    with wave.open(str(path)) as f:
        if (f.getframerate(), f.getsampwidth(), f.getnchannels()) != (16000,2,1):
            raise ValueError('expected mono PCM16 16 kHz')
        x = np.frombuffer(f.readframes(f.getnframes()), '<i2').astype(float)/32768
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(x,(200,200)),400)[::160]
    energy=np.sqrt(np.mean(frames**2,axis=1)); active=np.where(energy>max(.002,energy.max()*.045))[0]
    if len(active)<4: return None
    frames=frames[active[0]:active[-1]+1]; p=np.abs(np.fft.rfft(frames*np.hanning(400),512))**2
    hz=700*(10**(np.linspace(0,2595*np.log10(1+7800/700),26)/2595)-1); freqs=np.fft.rfftfreq(512,1/16000)
    bank=np.maximum(0,np.minimum((freqs-hz[:-2,None])/(hz[1:-1]-hz[:-2])[:,None],(hz[2:,None]-freqs)/(hz[2:]-hz[1:-1])[:,None]))
    v=np.log(1e-6+p@bank.T); v-=v.mean(axis=1,keepdims=True)
    grid=np.linspace(0,len(v)-1,32); return np.stack([np.interp(grid,np.arange(len(v)),s) for s in v.T]).flatten()

def train(rows,path):
    x=np.stack([features(DATA/r['file']) for r in rows]); y=np.eye(len(LABELS))[[LABELS.index(r['label']) for r in rows]]
    mean=x.mean(0); scale=x.std(0).clip(.5); x=(x-mean)/scale; gamma=1/x.shape[1]
    kernel=np.exp(-gamma*((x[:,None]-x)**2).sum(2)); alpha=np.linalg.solve(kernel+.02*np.eye(len(x)),y)
    np.savez_compressed(path,x=x,alpha=alpha,mean=mean,scale=scale,gamma=gamma,labels=LABELS)

def predict(model, path):
    v=features(path)
    if v is None:return 'reject'
    v=(v-model['mean'])/model['scale']; score=np.exp(-model['gamma']*((model['x']-v)**2).sum(1))@model['alpha']
    return str(model['labels'][score.argmax()]) if score.max()>=.25 else 'reject'

def report(rows):
    return {'correct_known':sum(r['pred']==r['label'] for r in rows if r['label']!='reject'),
            'known':sum(r['label']!='reject' for r in rows),'unknown_accepted':sum(r['pred']!='reject' for r in rows if r['label']=='reject'),
            'unknown':sum(r['label']=='reject' for r in rows),'rows':rows}

def main():
    p=argparse.ArgumentParser();p.add_argument('--whisper',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=json.loads((DATA/'manifest.json').read_text(encoding='utf-8-sig'));tr=[r for r in rows if r['split']=='train'];te=[r for r in rows if r['split']=='test'];assert not {r['speaker'] for r in tr}&{r['speaker'] for r in te}
    if a.whisper:
        from faster_whisper import WhisperModel
        from voice_demo import decode_wav
        from contracts import parse_command
        from time import perf_counter
        m=WhisperModel(str(a.whisper.resolve(strict=True)),device='cpu',compute_type='int8',cpu_threads=4,local_files_only=True);name='whisper'
        for r in te:
            t=perf_counter();seg,_=m.transcribe(decode_wav(DATA/r['file']),language='zh',beam_size=3,temperature=0,condition_on_previous_text=False);r['transcript']=''.join(s.text for s in seg).strip();r['seconds']=round(perf_counter()-t,3)
            try:r['pred']=parse_command(r['transcript'])
            except ValueError:r['pred']='reject'
    else:
        name='kernel';path=a.out/'commands_v1.npz';train(tr,path)
        with np.load(path) as model:
            for r in te:r['pred']=predict(model,DATA/r['file'])
    result=report(te);result.update(source='synthetic TTS, unseen voice, shared phrases',model=name,train_count=0 if a.whisper else len(tr));(a.out/(name+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print({k:v for k,v in result.items() if k!='rows'})
if __name__=='__main__':main()
