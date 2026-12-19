"""Independent metrics from raw logs. Write a compact, human-readable results table."""
from bench import *
import csv,hashlib

def num(d,k):
    return round(float(d[k]),5)

def rows():
    for key in ('exact','mild','medium','challenge'):
        for form in ('walk','roll'):
            stem=key+'_'+form
            m=json.loads((HERE/(stem+'.json')).read_text(encoding='utf8'))
            tr=np.load(HERE/(stem+'.npz'))['trace']
            t,x,y,z,e,roll,pitch,yaw,vx,vy,home=tr.T
            n=m['lap_samples'] or len(t)
            assert len(t)==m['all_samples']
            assert np.allclose(np.diff(t),.005,rtol=0,atol=1e-10)
            assert np.max(np.abs(e))==m['all_max_mm']
            assert np.allclose(1000*arena.track_error(x,y),e,rtol=0,atol=1e-10)
            if m['complete']:
                assert (x[n-5]<0<=x[n-1] and abs(y[n-1])<.25 and
                        np.unwrap(yaw[:n])[-1]>math.tau-.48)
                s=np.array([projection(a,b)[0] for a,b in zip(x[:n],y[:n])])
                arc=np.unwrap(s,period=L)[-1]-s[0]
                assert arc>=L-1e-10 and abs(arc-m['projected_travel_m'])<1e-8
            assert np.isclose(np.max(np.abs(e[:n])),m['lap_max_mm'])
            assert np.isclose(np.sqrt(np.mean(e[:n]**2)),m['lap_rms_mm'])
            tail_speed=1000*np.hypot(vx[-401:],vy[-401:])
            record=[stem, str(m['complete']),round(m['lap_seconds'] or m['all_seconds'],2),
                    n,num(m,'lap_max_mm'),num(m,'lap_rms_mm'),m['lap_exceed'],num(m,'all_max_mm'),
                    num(m,'stop_peak_home_mm'),round(home[-1],5),round(float(tail_speed.max()),5)]
            yield list(map(str,record))

def write():
    headers=['试验','完圈','过线秒数','全圈点数','峰值 mm','RMS mm','超限点','含停峰值 mm','收步半径峰值 mm','末点半径 mm','末两秒最大速率 mm/s']
    table=list(rows())
    with (HERE/'指标.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f)
        out.writerow(headers)
        out.writerows(table)
    md=['| '+' | '.join(headers)+' |','|'+':--|'*len(headers)]
    md.extend('| '+' | '.join(row)+' |' for row in table)
    (HERE/'实测表.md').write_text('\n'.join(md)+'\n',encoding='utf8')
    print('\n'.join(md))
    hashes={}
    for p in (ROOT/'arena.py',ROOT/'locomotion.py',ROOT/'plant.py',ROOT/'pilot.py',ROOT/'physics/ft_fit/compare.py',
              ROOT/'physics/ft_fit/geometry.json',HERE/'precision_lap.py',HERE/'bench.py',HERE/'validate.py',
              HERE/'exact_walk.npz',HERE/'exact_roll.npz',HERE/'camera_walk.npz',HERE/'camera_roll.npz'):
        hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    (HERE/'sha256.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':write()
