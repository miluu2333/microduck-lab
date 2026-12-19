"""From this directory: python -B retest_lite.py. Uses the local ToF Lite, no display or RGB."""
import datetime,hashlib,json,struct,sys,shlex
import numpy as np
from pathlib import Path
import link_board as link
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from mapping import Mapper
lite=here.parents[3]/'MaixCAM-Pro_TOF100自检'/'tof_lite'/'main.py'
# A transparent draw hook copies only complete matrices before the original render.
capture="""import main,struct,time
draw=main.draw
with open('raw.bin','wb') as f:
    def save(dev,depth,fps):
        f.write(struct.pack('<d10000H',time.monotonic(),*(int(v) for row in depth for v in row)))
        return draw(dev,depth,fps)
    main.draw=save
    main.run(headless=True,limit=24)
"""
def process(dest,raw):
    import cv2
    data=np.frombuffer(raw,dtype=[('t','<f8'),('d','<u2',(100,100))])
    m=Mapper(hfov_deg=70.,vfov_deg=60.)
    valid=[]
    for row in data:
        d=row['d']
        ok=(d>=200)&(d<=2500)
        valid.append(int(ok.sum()))
        if ok.sum()>=100:
            m.update(np.where(ok,d,0).astype(np.uint16),0.,0.,0.)
    info=dict(complete=len(data),accepted=m.frames,valid_pixels=valid,source='ToF Lite',
              assumptions='fixed pose, optical Z, 70x60 deg, 0.32 m height, uncalibrated')
    (dest/'quality.json').write_text(json.dumps(info,indent=2))
    print(info)
    if len(data):np.savez_compressed(dest/'depth.npz',ts=data['t'],depth=data['d'])
    if not m.frames: return False
    state=m.snapshot()
    (dest/'map.json').write_text(json.dumps(dict(quality=info,map=state),ensure_ascii=False),encoding='utf8')
    grid=np.array([[int(x) for x in row] for row in state['grid']])
    colors=np.array([[46,38,32],[230,237,235],[84,89,225],[103,120,133]],dtype=np.uint8)
    img=cv2.resize(colors[grid[::-1]],(720,720),interpolation=cv2.INTER_NEAREST)
    cv2.arrowedLine(img,(360,360),(393,360),(255,120,25),3)
    (dest/'map.png').write_bytes(cv2.imencode('.png',img)[1].tobytes())
    return True
def main():
    dest=here/('lite_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    dest.mkdir()
    with link.connect() as c:
        work=link.run(c,'mktemp -d /tmp/duck_lite_XXXXXX').decode().strip()
        assert work.startswith('/tmp/duck_lite_') and work[-6:].isalnum()
        link.WORK=work
        prefix='cd '+shlex.quote(work)+' && '
        try:
            link.upload(c,[lite])
            digest=hashlib.sha256(lite.read_bytes()).hexdigest()
            assert link.run(c,prefix+'sha256sum main.py').decode().split()[0]==digest
            result=link.run(c,prefix+'python -Bu -c '+shlex.quote(capture)+' 2>&1; echo "return=$?"')
            (dest/'lite.log').write_bytes(result)
            print(result.decode(errors='replace')[-500:])
            raw=link.run(c,prefix+'cat raw.bin')
        finally:
            link.run(c,prefix+'rm -f main.py raw.bin && cd /tmp && rmdir '+shlex.quote(work))
    return 0 if process(dest,raw) else 2
if __name__=='__main__':raise SystemExit(main())
