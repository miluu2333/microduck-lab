"""Offline evidence checks. Python >=3.10 + NumPy, no network or simulator.
python -B verify.py               core checks + all adjacent 5 ms runs
python -B verify.py --local       only this subfolder
python -B verify.py --pixels      also solve 249 images at nominal and +/-2 px
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,hashlib,json,math,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
O=P/'光学'
def require(ok,why):
    if not ok:raise ValueError(why)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        while part:=stream.read(1024*1024):h.update(part)
    return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def checkclose(a,b):
    np.testing.assert_allclose(a,b,atol=1e-7,rtol=0,equal_nan=False)
def errors(x,y):
    return (np.hypot(np.maximum(np.abs(x)-.51,0.),y-.84)-.84)*1000
def trace(row):
    path=P.parent/row['export']
    require(path.parent==P.parent and path.suffix=='.npz','unexpected trace path')
    require(sha(path)==row['export_sha256'],path)
    with np.load(path,allow_pickle=False) as b:data=b['trace']
    require(data.shape==(row['samples'],11) and np.isfinite(data).all(),path)
    t,x,y,z,e,roll,pitch,yaw,vx,vy,r=data.T
    checkclose(t[0],0.);checkclose(t[-1],row['seconds']);checkclose(np.diff(t),.005)
    a=errors(x,y)
    radius=np.hypot(x,y)*1000.
    checkclose(e,a);checkclose(r,radius);checkclose(radius[0],0.);checkclose(radius[-1],row['final'])
    checkclose(np.max(abs(a)),row['peak']);checkclose(np.sqrt(np.mean(a*a)),row['rms'])
    checkclose(np.sum(abs(a)>5.),row['exceed'])
    H=.51;R=.84;L=4*H+math.tau*R
    s=np.where(x>H,H+R*np.arctan2(x-H,R-y),np.where(x< -H,3*H+R*(np.arctan2(x+H,R-y)+math.tau),
              np.where(y>R,2*H+math.pi*R-x,x)))
    s=np.unwrap(s,period=L)
    u=np.unwrap(yaw)
    idx=np.flatnonzero((x[:-1]<0)&(x[1:]>=0)&(abs(y[1:])<.25)&(s[1:]>=L-1.e-10)&(u[1:]-u[0]>math.tau-.48))+1
    require(bool(len(idx))==row['full'],path)
    speed=1000*np.max(np.hypot(vx[-801:],vy[-801:]))
    checkclose(speed,row['speed'])
    if len(idx):
        k=int(idx[0]);checkclose(t[k],row['cross']);checkclose(np.max(radius[k:]),row['home'])
        checkclose(np.sum(radius[k:]>5.),row['home_exceed'])
        accepted=(len(t)-k>=801 and max(radius[k:])<=5 and speed<5 and max(abs(a))<=5
                  and z.min()>=.075 and min(np.cos(roll)*np.cos(pitch))>=.5)
    else:
        require(row['cross'] is None and row['home'] is None,path);accepted=False
    require(bool(accepted)==row['passed'],path)
def static():
    groups=table(O/'groups.csv')
    for form in ('walk','roll'):
        rows=table(O/f'v2_{form}.csv')
        for g in (r for r in groups if r['form']==form and r['rule']=='v2'):
            prefix={'fixed':'fixed','gain':'drift','shift':'moved','extra':'new'}[g['condition']]
            tests=[r for r in rows if r['case'].startswith(prefix)]
            seen=[r for r in tests if r['status']=='ok']
            require(len(tests)==int(g['tests']) and len(seen)==int(g['accepted']),g)
            require(sum(float(r['xy_mm'])>5 for r in seen)==int(g['false_xy']),g)
            require(sum(r['old']=='ok' and float(r['xy_mm'])>5 for r in tests)==int(g['base_false']),g)
            checkclose(max(abs(float(r['side_mm'])) for r in seen),float(g['max_side']))
    require(sha(O/'dynamic_fixture_only.npz')==read(O/'dynamic_estimated.json')['source'],'fixture')
def images():
    import pixel_reader as px
    with np.load(O/'samples.npz',allow_pickle=False) as a:
        rgb,profiles,truth,starts,forms=[a[k] for k in ('jpeg_rgb','measurement','truth_xyyaw','step','form')]
    require(len(rgb)==249,'image count')
    sums=table(O/'summary.csv')
    for off,code in ((0,'base'),(-2,'cx-2'),(2,'cx+2')):
        px.CX=159.5+off
        for form in ('walk','roll'):
            dist=[];side=[]
            for i in np.flatnonzero(forms==form):
                prior=profiles[i,7:10]
                pos,fit=px.locate(rgb[i],*profiles[i,10:12],tuple(prior),codec=True,tilt_prior=.0018)
                if not off:checkclose([*pos,*fit],profiles[i,1:7])
                require(starts[i]==0 or (np.linalg.norm(pos[:2]-prior[:2])<=.022 and abs(px.wrap(pos[2]-prior[2]))<=.08),'innovation')
                dist.append(np.linalg.norm(pos[:2]-truth[i,:2])*1e3)
                side.append(abs(errors(*pos[:2])-errors(*truth[i,:2])))
            s=next(r for r in sums if r['form']==form and r['case']==code)
            checkclose(max(dist),float(s['xy_mm_max']));checkclose(max(side),float(s['side_mm_max']))
            require(sum(x>5 for x in dist)==int(s['xy_mm_bad5']),s)
    print('OK: 249 archived images at 3 calibration settings')
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--local',action='store_true');a.add_argument('--pixels',action='store_true')
    opt=a.parse_args()
    for line in (P/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines():
        checksum,name=line.split(' ',1)
        require((P/name).resolve().is_relative_to(P) and sha(P/name)==checksum,name)
    index=read(P/'试验索引.json')
    rows=index['rows'];locks=index['locked']
    require(len(rows)==len(set(r['id'] for r in rows))==41,'index')
    for g,category in index['groups'].items():
        ids={r['export'] for r in rows if r['group']==g}
        require(ids=={r['父目录轨迹文件'] for r in table(P/'表格'/(category+'.csv'))},g)
    for r in rows:
        if r['group'] in ('tuned','optical','rails'):
            require(r['gait']==locks[r['form']]['gait'],r['id'])
    held=[r for r in rows if r['group']=='tuned']
    require(len(held)==8 and all(r['passed'] for r in held),'held outcomes')
    for form in ('walk','roll'):
        require(sorted(r['seed'] for r in held if r['form']==form)==sorted(locks[form]['seeds']),form)
    static()
    print('OK: local checksums, 41 rows, 4 paired seeds and rejection counts')
    if opt.pixels:images()
    if opt.local:
        print('Skipped parent trajectories. No 5 ms reconstruction in --local mode.');return
    parent={r['id']:r for r in read(P.parent/'指标与来源.json')}
    for r in rows:
        require(r==parent[r['id']],r['id'])
        trace(r)
    print('OK: 41 simulated traces, including %d / %d held runs, %d held samples.'%
          (sum(r['passed'] for r in held),len(held),sum(r['samples'] for r in held)))
    print('Negative controls included. No hardware claim.')
if __name__=='__main__':main()

