import json,torch,os
from mjlab.envs import ManagerBasedRlEnv
from roller_env import make_cfg
from integrated import gait
cfg=make_cfg(False,'angle');cfg.scene.num_envs=16;cfg.seed=1910
env=ManagerBasedRlEnv(cfg,device='cuda:0')
try:
    env.reset(); info=gait.probe(env);print(info,flush=True)
    ledger=env.domain_ledger
    mu=ledger['friction'].clone(); ids=ledger['ground_ids']+ledger['wheel_ids']
    assert len(ledger['wheel_ids'])==4 and len(ledger['ground_ids'])>=1
    assert len(info['wheel_joints'])==4 and info['contact_shape'] is not None
    assert mu.std()>.001 and mu.min()>=.20 and mu.max()<=.35
    torch.testing.assert_close(env.sim.model.geom_friction[:,ids,0],mu[:,None].expand(-1,len(ids)))
    print('FRICTION',mu.tolist(),ledger['wheel_names'],flush=True)
    dist={}
    for i in range(32):
        obs,r,*_=env.step(torch.randn((16,14),device=env.device)*.03)
        assert torch.isfinite(r).all()
        term=env.command_manager.get_term('roller'); out,br=gait.gait_eval(env,term.batch(env))
        for k,v in br.items():dist[k]=max(dist.get(k,0),v.abs().max().item())
    assert max(dist.values())>0
    report={'mu':mu.tolist(),'geom_ids':ids,'probe':info,'peak':dist,'domain':os.environ['ROLLER_DOMAIN']}
    print(report,flush=True);open('reports/low_check.json','w').write(json.dumps(report,indent=2,default=str))
finally:env.close()
