from probe import HERE,setup,run,vision,np,json


def main():
    for e in [-.05,.05]:
        assert e*vision.bearing(vision.road_image(0,e,0,0))<0
    sim=setup(True,True)
    m=sim[0]
    wheels=[m.jnt_dofadr[j] for j in range(m.njnt) if m.joint(j).name.startswith('passive_')]
    rows=[]
    traces={}
    for fr in [.0015,.003]:
        m.dof_frictionloss[wheels]=fr
        for case,dy,curve in [('straight',0,0),('left',0,0),('right',0,0),('coast',0,0),('straight',.05,0),('straight',-.05,0),('vision',.05,0),('vision',-.05,0),('vision',0,1/1.5),('vision',0,-1/1.5)]:
            r,a=run(sim,case,.8,1,.5,dy,curve)
            offset=vision.offset(a[:,1],a[:,2],curve)
            r.update(friction=fr,initial_y=dy,curvature=curve,trace=len(rows),end_offset_cm=round(offset[-1]*100,2),last_second_abs_offset_cm=round(np.mean(abs(offset[-50:]))*100,2))
            if case in ('left','right'):
                del r['last_second_abs_offset_cm'],r['end_offset_cm']
            if case=='coast' and not r['fell']:
                r['coast_path_m']=round(np.sum(np.linalg.norm(np.diff(a[149:,1:3],axis=0),axis=1)),3)
            rows.append(r)
            traces[str(r['trace'])]=a
            print(fr,case,dy,curve,r['x_m'],r.get('end_offset_cm'),r['yaw_deg'],r.get('last1s_mae_deg'),r.get('missed_frames'),r['fell'],flush=True)
    for start in [0,10]:
        for idx in (1,2,3):
            np.testing.assert_array_equal(traces[str(start)][:100],traces[str(start+idx)][:100])
    (HERE/'moving.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    np.savez_compressed(HERE/'moving.npz',**traces)

if __name__=='__main__':
    main()
