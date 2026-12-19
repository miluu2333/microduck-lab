from probe import *
rows=[]
for hd in [True,False]:
    sim=setup(hd,hd)
    m=sim[0]
    wheels=[m.jnt_dofadr[j] for j in range(m.njnt) if m.joint(j).name.startswith('passive_')]
    for fr in [.003,.001,.0002,0.]:
        m.dof_frictionloss[wheels]=fr
        for scale in [.8,1.]:
            for drive in [.6,.5]:
                r,_=run(sim,'straight',scale,int(hd),drive)
                r.update(rear_hd=hd,friction=fr,drive=drive)
                print(hd,fr,scale,drive,r['x_m'],r['y_m'],r['yaw_deg'],r['fell'],flush=True)
                rows.append(r)
(HERE/'sweep.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
