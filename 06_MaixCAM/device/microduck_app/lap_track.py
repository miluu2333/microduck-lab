"""One manual lap. Tail the local odometry producer; never integrate commands."""
import json, math, os, time
from pathlib import Path

class Lap:
    def __init__(self, source='/tmp/microduck-odom.jsonl', root='/root/microduck-laps'):
        self.source, self.root = Path(source), Path(root)
        self.active=False; self.map=[]; self.msg=''; self.reader=None

    def start(self):
        self.active=True; self.map=[]; self.points=[]; self.last=None; self.origin=None; self.gap=True; self.msg='WAIT ODOM'; self.buf=b''
        if self.source.is_file():
            self.reader=self.source.open('rb'); self.reader.seek(0,2)

    def poll(self):
        if not self.active:return
        if self.reader is None:
            if not self.source.is_file():return
            self.reader=self.source.open('rb')
        parts=(self.buf+self.reader.read(65536)).split(b'\n'); self.buf=parts.pop()
        for raw in parts:
            try:
                d=json.loads(raw);t,x,y=[float(d[k]) for k in ('t','x_m','y_m')]
                if not all(map(math.isfinite,(t,x,y))) or d['status'] not in ('estimate','switch','anchor'):raise ValueError()
            except (TypeError,KeyError,ValueError): self.gap=True; continue
            if self.last is not None and t<=self.last: self.gap=True;continue
            split=self.gap or self.last is None or t-self.last>.15 or d['status']=='anchor'
            if self.origin is None:self.origin=(x,y)
            self.points.append((t,x-self.origin[0],y-self.origin[1],int(split))); self.last=t;self.gap=False;self.msg='REC ODOM'

    def end(self,reason):
        if not self.active:return
        try:self.poll()
        finally:
            self.active=False
            if self.reader:self.reader.close();self.reader=None
        if len(self.points)<2:self.msg='NO ODOM TRACK';return
        self.root.mkdir(parents=True,exist_ok=True)
        folder=self.root/(time.strftime('%Y%m%d-%H%M%S')+'-'+os.urandom(3).hex());folder.mkdir()
        pts=self.points; xs=[p[1] for p in pts];ys=[p[2] for p in pts];scale=min(218/max(.05,max(xs)-min(xs)),158/max(.05,max(ys)-min(ys)))
        xy=[(round(120+(x-(maxx+minx)/2)*scale),round(90-(y-(maxy+miny)/2)*scale),br) for maxx,minx,maxy,miny in [(max(xs),min(xs),max(ys),min(ys))] for _,x,y,br in pts]
        self.map=[p for i,p in enumerate(xy) if not i or p[2] or p[:2]!=xy[i-1][:2]]
        path=' '.join(('M' if b else 'L')+f'{x} {y}' for x,y,b in self.map)
        gap=math.hypot(xs[-1],ys[-1]);self.msg=f'END GAP {gap:.2f} m'
        (folder/'xy.csv').write_text('time_s,x_m,y_m,new_segment\n'+''.join(','.join(map(str,p))+'\n' for p in pts))
        markers=''.join(f'<circle cx="{x}" cy="{y}" r="3" fill="{c}"/>' for (x,y,_),c in [(xy[0],'green'),(xy[-1],'red')]);(folder/'track.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 210"><rect width="240" height="210" fill="white"/><path d="{path}" fill="none" stroke="navy"/>{markers}<text x="5" y="200" font-size="10">{reason} | end gap {gap:.3f} m | {scale:.1f} px/m</text></svg>')
