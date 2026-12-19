"""Read the full raw traces again and rebuild a concise table of all runs."""
from bench import *
import csv,hashlib

def build(folder='tests'):
    root=HERE/folder
    table=[]
    headers=['档位','形态','工况','种子','XY噪声mm','航向噪声°','延迟ms','X偏置mm','Y偏置mm','航向偏置°','速度噪声mm/s','完圈','过线时刻s','总时长s','过线采样数','横向全程峰值mm','横向全程RMSmm','超限点','过线后起点距离最大mm','末点距起点mm','末4s峰速mm/s','联合通过']
    for p in sorted(root.glob('*.json')):
        m=json.loads(p.read_text(encoding='utf8'))
        q=p.with_suffix('.npz')
        if not q.is_file():continue
        tr=np.load(q)['trace']
        t,x,y,z,e,roll,pitch,yaw,vx,vy,r=tr.T
        check=1000*(np.hypot(np.maximum(0.,abs(x)-arena.HALF),y-arena.RADIUS)-arena.RADIUS)
        np.testing.assert_allclose(e,check,rtol=0,atol=1e-10)
        np.testing.assert_allclose(r,1000*np.hypot(x,y),rtol=0,atol=1e-10)
        assert np.allclose(np.diff(t),.005,atol=1e-10,rtol=0.) and t[0]==0.
        assert np.isclose(max(abs(e)),m['max_mm']) and sum(abs(e)>5.)==m['exceed_samples']
        assert np.isclose(np.sqrt(np.mean(e*e)),m['rms_mm'])
        if m['complete']:
            n=m['lap_samples']
            assert abs(y[n-1])<.25 and x[n-5]<0<=x[n-1] and np.unwrap(yaw[:n])[-1]>math.tau-.48
            assert np.unwrap([projection(a,b)[0] for a,b in zip(x[:n],y[:n])],period=L)[-1]>=L-1e-10
            assert np.isclose(max(r[n-1:]),m['stop_peak_mm'])
            assert np.isclose(max(1000*np.hypot(vx[-801:],vy[-801:])),m['last4_speed_mm_s'])
        ok=m['complete'] and max(abs(e))<=5 and max(r[n-1:])<=5 and max(1000*np.hypot(vx[-801:],vy[-801:]))<5
        assert ok==m['success']
        row=[m['profile'],m['form'],m['case'],m['seed'],m['noise_mm'],m['yaw_noise_deg'],m['delay_steps']*5,*m['bias_mm'],m['yaw_bias_deg'],m['speed_noise_mm_s'],m['complete'],m['lap_seconds'],m['seconds'],m['lap_samples'],m['max_mm'],m['rms_mm'],m['exceed_samples'],m['stop_peak_mm'],m['stop_mm'],m['last4_speed_mm_s'],m['success']]
        table.append([round(v,6) if type(v)==float else v for v in row])
    with (root/'results.csv').open('w',encoding='utf-8-sig',newline='') as h:
        writer=csv.writer(h)
        writer.writerow(headers)
        writer.writerows(table)
    ix=[0,1,2,3,12,13,15,16,18,19,20,21]
    doc=['| '+' | '.join(headers[k] for k in ix)+' |','|'+':--|'*len(ix)]
    for row in table:
        values=[(f'{row[k]:.3f}' if type(row[k])==float else str(row[k])) for k in ix]
        doc.append('| '+' | '.join(values)+' |')
    (root/'results.md').write_text('\n'.join(doc)+'\n',encoding='utf8')
    for profile in ('standard','fast','robust'):
        for f in ('walk','roll'):
            rows=[r for r in table if r[:2]==[profile,f]]
            if rows:
                print(profile,f,len(rows),'pass',sum(r[-1] for r in rows),'peak (mm)',max(r[15] for r in rows),'parking (mm)',max((r[18] or -1) for r in rows))
    with (root/'sha256.txt').open('w',encoding='utf8') as out:
        for p in [HERE/'precision_stop.py',HERE/'precision_lap.py',HERE/'stop_test.py',HERE/'stop_report.py',*sorted(root.glob('*.npz'))]:
            print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(HERE),file=out)

if __name__=='__main__':build(*sys.argv[1:])
