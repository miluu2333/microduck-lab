from common import *

def diagnostic(f):
    bot=plant.make_plant('ft',f)
    d,m=bot.d,bot.m
    key='standard_'+f+'_exact_target.npz'
    commands=np.load(OLD/'tests'/key)['target_rad']
    q=np.array([1.,0.,0.,0.])
    vimu=np.zeros(3)
    raw=np.empty(9)
    offset=m.site('imu').pos
    print(f,'offset',offset)
    rec=[]
    for i,cmd in enumerate(commands[:2000]):
        bot.bam.q_target[:]=cmd
        bot.bam.update()
        w0=d.qvel[3:6].copy()
        v0=d.qvel[:3].copy()
        q0=d.qpos[3:7].copy()
        mj.mj_step(m,d)
        w=d.sensor('imu_ang_vel').data.copy()
        a=d.sensor('imu_accel').data.copy()
        mj.mju_quatIntegrate(q,w,.005)
        mj.mju_quat2Mat(raw,q)
        A=raw.reshape(3,3)
        diff_ang=np.linalg.norm(w0-w)
        err_angle=np.linalg.norm(q0-q)
        aW=A@a+np.array([0.,0.,-9.81])
        vhat=vimu-A@np.cross(w,offset)
        err_v=vhat-v0
        vimu+=aW*.005
        if (i+1)%4==0:mj.mj_forward(m,d)
        rec.append([d.time,diff_ang,err_angle,*err_v,*w,*aW])
    r=np.array(rec)
    print(np.max(abs(r),axis=0).round(6))
    print('100ms drift',np.percentile(abs(r[20:,3:5]-r[:-20,3:5]),[50,95,100],axis=0).round(5))
    print(r[100:141:5,:6].round(5))
    bot.close()
if __name__=='__main__':
    for f in ['walk','roll']:diagnostic(f)

