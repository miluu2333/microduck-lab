"""Repeatable offline acoustic stress check; no microphone, dispatch, or motors."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from contracts import parse_command
from voice_demo import decode_wav


CASES={
    'red_marker':('commands_v1/Yaoyao_red_marker_0_0.wav',),
    'status':('commands_v1/Yaoyao_status_0_0.wav',),
    'stop':('commands_v1/Yaoyao_stop_0_0.wav',),
    'reject':('challenge_v1/challenge_1.wav','challenge_v1/challenge_5.wav',
              'challenge_v1/challenge_7.wav','challenge_v1/challenge_12.wav'),
}
CHALLENGE_DIR=Path(__file__).parent/'fixtures'/'challenge_v1'


def reject_set(everything=False):
    """All challenge recordings are negatives; `everything` uses the whole set."""
    if not everything:return CASES['reject']
    return tuple(f'challenge_v1/{p.name}' for p in sorted(CHALLENGE_DIR.glob('*.wav')))


def distort(pcm,mode,rng):
    p=pcm.copy()
    if mode=='near':return p
    elif mode=='echo':
        p[1120:]+=.35*pcm[:-1120]
        p[3040:]+=.19*pcm[:-3040]
    elif mode=='noise12':
        ref=np.sqrt(np.mean(np.square(p,dtype=np.float64)))
        p+=rng.normal(0,ref*10**(-12/20),size=p.shape)
    elif mode=='far':p*=.23
    else:raise ValueError(mode)
    return np.clip(p,-1.,1.)


ALLOWED=('red_marker','status','stop')
def spectral_gate(pcm,rate=16000,size=512,hop=256,floor_pct=20.,over=2.):
    """Generic noise gate: subtract a percentile noise floor from the magnitude STFT."""
    p=np.asarray(pcm,dtype=np.float64)
    window=np.hanning(size);pad=size//2
    padded=np.concatenate([np.zeros(pad),p,np.zeros(pad)])
    frames=np.lib.stride_tricks.sliding_window_view(padded,size)[::hop]
    spec=np.fft.rfft(frames*window,axis=1)
    mag=np.abs(spec)
    noise=np.percentile(mag,floor_pct,axis=0)
    mask=np.clip((mag-over*noise)/(mag+1e-9),0.,1.)
    clean=np.fft.irfft(spec*mask,axis=1)*window
    out=np.zeros(len(padded));norm=np.zeros(len(padded))
    for i,frame in enumerate(clean):
        start=i*hop
        out[start:start+size]+=frame
        norm[start:start+size]+=window**2
    out=np.where(norm>1e-9,out/np.maximum(norm,1e-9),0.)[pad:pad+len(p)]
    peak=np.max(np.abs(out)) or 1.
    return np.clip(out/peak*np.max(np.abs(p)),-1.,1.)


def front_end(pcm,kind):
    if kind=='none':return pcm
    if kind=='preemphasis':
        p=np.asarray(pcm,dtype=np.float64)
        return np.clip(np.concatenate([p[:1],p[1:]-.97*p[:-1]]),-1.,1.)
    if kind=='gate':return spectral_gate(pcm)
    raise ValueError(kind)


MODES=('near','echo','noise12','far')


def summarize(rows):
    """Per-mode counts plus an explicit whitelist decision (no widening on misses)."""
    per={}
    for mode in MODES:
        part=[r for r in rows if r['mode']==mode]
        if not part:continue
        positives=[r for r in part if r['expected']!='reject']
        negatives=[r for r in part if r['expected']=='reject']
        per[mode]=dict(mode=mode,positives=len(positives),
                       positive_ok=sum(r['recognized']==r['expected'] for r in positives),
                       negatives=len(negatives),
                       false_command=sum(r['recognized']!='reject' for r in negatives),
                       false_search=sum(r['recognized']=='red_marker' for r in negatives))
    misses=[dict(file=r['file'],mode=r['mode'],expected=r['expected'],recognized=r['recognized'])
            for r in rows if r['expected']!='reject' and r['recognized']!=r['expected']]
    false_command=sum(v['false_command'] for v in per.values())
    positive_ok=sum(v['positive_ok'] for v in per.values())
    positives=sum(v['positives'] for v in per.values())
    if false_command:decision='do_not_dispatch'
    elif positive_ok<positives:decision='keep_whitelist_no_widen'
    else:decision='keep_whitelist'
    return dict(per_mode=per,misses=misses,allowed_actions=list(ALLOWED),decision=decision)


def run(model,out,beam=3,frontend='none',everything=False):
    from faster_whisper import WhisperModel

    out.mkdir(parents=True,exist_ok=False)
    asr=WhisperModel(str(model.resolve(strict=True)),device='cpu',compute_type='int8',
                     cpu_threads=4,local_files_only=True)
    rows=[];rng=np.random.default_rng(20261210)
    cases=dict(CASES,reject=reject_set(everything))
    for wanted,paths in cases.items():
        for path in paths:
            pcm=decode_wav(Path(__file__).parent/'fixtures'/path)
            for mode in ('near','echo','noise12','far'):
                start=perf_counter()
                audio=front_end(distort(pcm,mode,rng),frontend)
                seg,_=asr.transcribe(audio,language='zh',beam_size=beam,temperature=0,
                                     condition_on_previous_text=False)
                text=''.join(x.text for x in seg).strip()
                try:got=parse_command(text)
                except ValueError:got='reject'
                rows.append(dict(file=path,mode=mode,expected=wanted,recognized=got,
                                 transcript=text,seconds=round(perf_counter()-start,3)))
                (out/'progress.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    negative=[r for r in rows if r['expected']=='reject']
    positive=[r for r in rows if r['expected']!='reject']
    result=dict(model_snapshot=model.name,source='synthetic TTS, deterministic single distortion',
                beam_size=beam,frontend=frontend,negatives_all=everything,
                false_search=sum(r['recognized']=='red_marker' for r in negative),
                false_command=sum(r['recognized']!='reject' for r in negative),negatives=len(negative),
                positive_ok=sum(r['recognized']==r['expected'] for r in positive),positives=len(positive),
                rows=rows,**summarize(rows))
    (out/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print({k:v for k,v in result.items() if k not in ('rows','per_mode','misses')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--beam',type=int,default=3)
    p.add_argument('--frontend',choices=['none','preemphasis','gate'],default='none')
    p.add_argument('--all-challenges',action='store_true',help='use all 20 challenge recordings as negatives')
    a=p.parse_args()
    run(a.model,a.out,a.beam,a.frontend,a.all_challenges)
