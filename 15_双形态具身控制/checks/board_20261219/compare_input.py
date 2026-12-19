"""Offline evidence for the legacy cloud adapter, using logged board gyroscope."""
import sys,json
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[3]/'06_MaixCAM'
sys.path.insert(0,str(base/'cloud'))
from vla_server import OnnxBackend,STAND_POSE
model=OnnxBackend(str(base/'device/microduck_app/velstand.onnx'))
meta=model.sess.get_modelmeta().custom_metadata_map
q=STAND_POSE
gyro=next(json.loads(line)['gyro'] for line in Path('cloud_board.log').read_text().splitlines() if line.startswith('{"seq"'))
frame=dict(q=q,dq=[0.]*14,gyro=gyro,quat=[1.,0.,0.,0.])
legacy=model._obs(frame)
reference=np.zeros((1,61),np.float32)
reference[0,:3]=gyro
reference[0,5]=-1
def predict(obs):
    return model.sess.run(None,{model.inp:obs})[0][0]
result=dict(observation_names=meta['observation_names'],action_scale=meta['action_scale'],legacy=legacy[0].tolist(),standing_relative_obs=reference[0].tolist(),max_raw_action_diff=float(abs(predict(legacy)-predict(reference)).max()))
print(result['max_raw_action_diff'])
Path('obs_check.json').write_text(json.dumps(result,indent=2))
