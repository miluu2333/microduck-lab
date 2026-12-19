from bench import *
import mujoco as mj

def standing(bot):
    m,d=bot.m,bot.d
    rb=bot.base
    print('zero',bot.zero,'COM',d.subtree_com[rb].round(4))
    for i in range(450):
        bot.bam.update()
        mj.mj_step(m,d)
        if i in [0,10,20,40,80,160,200,320,449]:
            print('%5.2f'%d.time, (d.qpos[:3]*1e3).round(2),'angles', (d.qpos[4:7]*114.59).round(3),'joints',(d.qpos[bot.q[:5]]-bot.zero[:5]).round(3),'COM',d.subtree_com[rb].round(4), 'contact',d.ncon)
    print('feet',[(m.geom(i).name,m.geom_type[i],(d.geom_xpos[i]*1000).round().astype(int), (m.geom_size[i]*1000).round().astype(int),m.geom_friction[i]) for i in range(m.ngeom) if m.geom_contype[i] and d.geom_xpos[i,2]<.065])
    jac=np.zeros((3,m.nv))
    mj.mj_jac(m,d,jac,None,np.array([0.,.04,0.]),m.body('ankle_left' if bot.form=='walk' else 'ankle_l_v1').id)
    print(jac[:,bot.v[:5]].round(3))
if __name__=='__main__':
    for f in ('walk','roll'):
        b=plant.make_plant('ft',f)
        standing(b)
        b.close()
