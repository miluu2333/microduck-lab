from contact_odom import *
import mujoco as mj
P=Path(__file__).resolve().parent;m=mj.MjModel.from_xml_path(str(P.parent/'microduck_maixcam.xml'));frames=np.load(P.parent/'guided_239.npy');report={}
for s,label in enumerate(('stand','turn_left','turn_right','squat_rise')):
    o=Odometry();est=[];switches=0
    for k,row in enumerate(frames[:,s]):
        q={name:float(row[m.joint(name).qposadr[0]]) for chain,_ in o.legs for name,*_ in chain};sample=dict(t=k*.04,q=q,quat_wxyz=row[3:7].tolist());r=o.update(**sample);est.append([r['x_m'],r['y_m']]);switches+=r['status']=='switch'
        if s==0 and k==0:(P/'sample.jsonl').write_text(json.dumps(sample)+'\n')
    truth=frames[:,s,:2]-frames[0,s,:2];errors=np.linalg.norm(est-truth,axis=1)*1000;report[label]=dict(frames=k+1,switches=switches,end_mm=round(errors[-1],2),max_mm=round(max(errors),2))
print(json.dumps(report,indent=2));(P/'validation.json').write_text(json.dumps(report,indent=2))
