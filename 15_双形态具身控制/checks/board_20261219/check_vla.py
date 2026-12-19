from link_board import *
import secrets,json,http.client,time,hashlib
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import mini_vla as vla
def request(path,data=None,key=None):
    h=http.client.HTTPConnection(HOST,8765,timeout=3)
    try:
        h.request('GET' if data is None else 'POST',path,None if data is None else json.dumps(data),{'Authorization':'Bearer '+(key or token),'Content-Type':'application/json'})
        r=h.getresponse()
        return r.status,r.read(),r.headers
    finally:h.close()
def state():
    code,b,_=request('/state')
    assert code==200
    return json.loads(b)
token=secrets.token_hex(20)
features=np.array([vla.encode((e,.13,0.),approach,False) for e in [-.65,-.1,.0,.2,.7] for approach in [0,1]])
np.save('inputs.npy',features)
expected=vla.network(features,vla.weights())
mode=sys.argv[1] if len(sys.argv)>1 else "fixture"
assert mode in ("fixture","real")
outdir=Path("vla_"+mode)
outdir.mkdir(exist_ok=True)
images=[]
for dx in (-24,0,24):
    scene=np.zeros((120,160,3),np.uint8)
    for j in range(3):
        x=40+40*j+dx
        scene[50:70,x-10:x+10,2-j]=230
    images.append(cv2.imencode(".jpg",scene)[1])
np.savez("cards.npz",*images)
records=[]
controls={}
with connect() as c:
    if mode=="real":check_camera_exclusive(c)
    upload(c,['dry_board.py','inputs.npy','cards.npz',vla.MODEL])
    i,o,_=c.exec_command('cd '+WORK+'; rm -f finish; python -Bu dry_board.py '+mode+' 2>&1',timeout=100)
    i.write(token+'\n')
    i.channel.shutdown_write()
    log=''
    try:
        while True:
            line=o.readline()
            log+=line
            if not line: raise RuntimeError(log[-1000:])
            if line.strip()=='READY':break
        controls['no_auth']=request('/state',key='invalid')[0]
        print('ready',state(),flush=True)
        last=-1
        for seq in range(1,22):
            cut=time.monotonic()+12
            while True:
                t=time.monotonic()
                st,p,h=request('/frame.jpg')
                if st==200 and int(h['X-Duck-Frame'])!=last:break
                if time.monotonic()>cut:raise RuntimeError(state())
                time.sleep(.045)
            frame=last=int(h['X-Duck-Frame'])
            rgb=cv2.imdecode(np.frombuffer(p,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1].copy()
            assert rgb.shape==(120,160,3)
            if seq==1:
                print('image',rgb.mean(),rgb.std(),flush=True)
            prompt='停止' if seq==21 else ('寻找'+vla.COLOURS[(seq-1)%3]+'色标志并靠近后停稳')
            intent=vla.predict(prompt,rgb,'walk',{})
            payload=dict(seq=2*seq,session=int(h['X-Duck-Session']),frame=frame,vx=intent['vx'],wz=intent['wz'],ttl_ms=intent['ttl_ms'])
            status,b,_=request('/intent',payload)
            row=dict(seq=2*seq,frame=frame,prompt=prompt,intent=intent,status=status,delay_ms=(time.monotonic()-t)*1000,ack=json.loads(b),sha=hashlib.sha256(p).hexdigest())
            records.append(row)
            if seq==1:
                controls['repeat']=request('/intent',payload)[0]
                controls['wrong_session']=request('/intent',dict(payload,session=0,seq=3))[0]
                controls['out_of_bounds']=request('/intent',dict(payload,wz=1.5,seq=3))[0]
            if seq==10:
                time.sleep(.49)
                controls['ttl_state']=state()
                controls['stale']=request('/intent',dict(payload,seq=21))[0]
                # stale publication advances sequence, reserve it
            time.sleep(.09)
        time.sleep(.5)
        controls['final']=state()
    finally:
        if 'READY' in log:run(c,'cd '+WORK+'; touch finish')
        log+=o.read().decode(errors='replace')
        outdir.joinpath('vla_board.log').write_text(log.replace(token,'[removed]'),encoding='utf8')
        outdir.joinpath('vla_pc.json').write_text(json.dumps(dict(records=records,controls=controls),ensure_ascii=False,indent=2),encoding='utf8')
    assert o.channel.recv_exit_status()==0,log[-700:]
events=[json.loads(x) for x in log.splitlines() if x.startswith('{"event"')]
mini=next(x for x in events if x['event']=='mini')
assert mini['sha']==hashlib.sha256(vla.MODEL.read_bytes()).hexdigest()
np.testing.assert_allclose(mini['output'],expected,atol=1e-5)
sink=[x for x in events if x['event']=='sink']
def matched(r):
    a=r['intent']
    return any(s['seq']==r['seq'] and np.allclose(s['vel'],[a['vx'],0.,a['wz']]) and s['at']<=r['ack']['board_time']+.35 for s in sink)
report=dict(mini_err=float(np.max(abs(expected-mini['output']))),requested=len(records),accepted=sum(r['status']==200 for r in records),missing=[r['seq'] for r in records if not matched(r)],frames=len(set(r['frame'] for r in records)),delays_ms=np.percentile([r['delay_ms'] for r in records],[50,95,100]).tolist(),end=events[-1],controls=controls)
print(report)
outdir.joinpath('vla.json').write_text(json.dumps(report,indent=2))


