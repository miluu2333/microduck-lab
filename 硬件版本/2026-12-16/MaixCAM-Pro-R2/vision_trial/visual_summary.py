"""Recompute raw 200 Hz peaks, directed crossings, accuracy and camera dropout counts."""
from common import *
import csv,hashlib

def check(p):
    q=p.with_suffix('.npz')
    if not q.exists():return None
    m=json.loads(p.read_text(encoding='utf8'))
    data=np.load(q)
    tr,est,vis=data['trace'],data['input_frame'],data['vision']
    t,x,y,z,e,roll,pitch,yaw,vx,vy,r=tr.T
    measured=len(est)
    assert measured==len(tr)-1==len(data['target_rad'])
    assert t[0]==x[0]==y[0]==0. and np.isfinite(tr).all()
    assert m['located']==len(vis) and m['processed']==len(vis)+m['dropped']
    assert len(data['frame_step'])==len(data['rgb'])
    assert m['samples']==len(tr)
    assert abs(t[-1]-m['seconds'])<1e-8
    np.testing.assert_allclose(np.diff(t),.005,atol=1e-10,rtol=0)
    raw=1000*(np.hypot(np.maximum(0.,np.abs(x)-arena.HALF),y-arena.RADIUS)-arena.RADIUS)
    np.testing.assert_allclose(e,raw,atol=1e-10,rtol=0)
    np.testing.assert_allclose(r,1000*np.hypot(x,y),atol=1e-9,rtol=0)
    if measured:
        np.testing.assert_array_equal(est[:,0],t[:-1])
    assert max(abs(e))==m['max_mm']
    assert np.sum(abs(e)>5.)==m['exceed_samples']
    assert abs(np.sqrt(np.mean(e*e))-m['rms_mm'])<1e-10
    m['key']=q.stem
    m['post5_mm']=m['post2_mm']=None
    m['recovery_count']=0
    m['max_image_gap_s']=None
    if len(vis)>1:
        dt=np.diff(vis[:,0])
        m['max_image_gap_s']=round(float(dt.max()),5)
        m['recovery_count']=int(np.sum(dt>m['period']*.005+.001))
    if m['complete']:
        n=m['lap_samples']
        assert x[n-5]<0<=x[n-1] and abs(y[n-1])<.25 and np.unwrap(yaw[:n])[-1]>math.tau-.48
        s=np.unwrap([projection(i,j)[0] for i,j in zip(x[:n],y[:n])],period=L)
        assert s[-1]>=L-1e-10 and abs(m['lap_seconds']-t[n-1])<1e-10
        assert abs(m['lap_rms_mm']-np.sqrt(np.mean(e[:n]**2)))<1e-10
        assert abs(m['stop_peak_mm']-max(r[n-1:]))<1e-10
        assert abs(m['last4_speed_mm_s']-max(1000*np.hypot(vx[-801:],vy[-801:])))<1e-10
        k=n-4
        while x[k]<0:k+=1
        assert x[k-1]<0<=x[k]
        m['post5_mm']=float(max(r[k:]))
        m['post2_mm']=float(max(r[-401:]))
        m['cross_m']=float(s[-1])
        assert bool(max(abs(e))<=5 and max(r[n-1:])<=5 and m['last4_speed_mm_s']<5)==m['success']
    else:assert not m['success']
    m['joint_check']=bool(m['success'] and m['post5_mm']<=5)
    if 'transport' in m:
        tx=np.loadtxt(HERE/(p.stem+'.queue.csv'),delimiter=',',skiprows=1,dtype=int)
        assert np.array_equal(tx[:,0],(np.arange(len(tx))*200+74)//75)
        assert np.all(np.isin(tx[:,1]-tx[:,0],(1,2)))
        assert len(tx)==m['transport']['packets'] and m['joint_check']==m['transport']['passed']
    return m

def summary():
    tested=[m for p in sorted(HERE.glob('*.json')) if (m:=check(p))]
    labels=['试验','已完圈','过线s','总时长s','物理样本','定位帧','丢帧','恢复','峰值mm','全圈RMSmm','超限样本','过线后半径mm','末4秒峰速mm/s','联合通过','结论']
    keys=['key','complete','lap_seconds','seconds','samples','located','dropped','recovery_count','max_mm','lap_rms_mm','exceed_samples','post5_mm','last4_speed_mm_s','joint_check','reason']
    def fmt(x):
        if x is None:return '—'
        if isinstance(x,float):return '%.3f'%x
        if isinstance(x,bool):return '是' if x else '否'
        return str(x)
    with (HERE/'实测.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(labels)
        writer.writerows([[r.get(k) for k in keys] for r in tested])
    with (HERE/'实测.md').open('w',encoding='utf8') as out:
        out.write('每行独立从原始站姿出发。停车半径从方向过线的 20 ms 判圈窗口内首次 5 ms 越线样本起算。未完圈的峰值只覆盖到停止试验为止。\n\n')
        out.write('| '+' | '.join(labels)+' |\n|'+':--|'*len(labels)+'\n')
        for m in tested:
            out.write('| '+' | '.join(fmt(m.get(k)) for k in keys)+' |\n')
            print(m['key'],m['reason'],fmt(m['max_mm']),fmt(m['post5_mm']),m['recovery_count'])
    with (HERE/'SHA256.txt').open('w',encoding='utf8') as out:
        paths=[*sorted(HERE.glob('*.py')),*sorted(HERE.glob('*.npz')),*sorted(HERE.glob('*.json')),
               OLD/'precision_lap.py',OLD/'precision_stop.py',APP/'arena.py',APP/'locomotion.py',APP/'plant.py',
               APP/'physics/ft_fit/geometry.json',APP/'physics/ft_fit/compare.py',
               HERE.parent/'actuation/bench_act.py',*[HERE.parent/'actuation/robust'/p for p in ('candidates.py','control.py','delay.py')]]
        for p in paths:
            print(hashlib.sha256(p.read_bytes()).hexdigest(),str(p),file=out)
if __name__=='__main__':summary()

