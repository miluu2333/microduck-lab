"""7.40 V private BAM input compensation. Keeps the original Pilot and physics."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'dock_740'
sys.path.insert(0,str(BASE))
from setup740 import configure,VIN,memory
CPU=configure() if __name__=='__main__' else None
import argparse,time,json,math
import mission740 as mission
import bam.feetech.actuator as feetech
import bam.mujoco as bam_mj
import numpy as np

raw_plant=mission.new_plant
raw_verify=mission.verify_plant
MODES={'ratio':30./VIN,'kp400':4.,'kp410':4.1}

def prepare(form,mode):
    b=raw_plant(form)
    act=b.bam.model.actuator
    if not isinstance(act,feetech.STS3215Actuator) or act.kp!=5. or act.vin!=VIN:
        raise ValueError('unexpected servo model')
    if b.bam.vin_drop_resistance!=.1 or b.bam.vin_min!=5.4:
        raise ValueError('voltage-drop model changed')
    act.kp=MODES[mode]
    raw_verify(b)
    return b

def model_report(b):
    core=raw_verify(b)
    act=b.bam.model.actuator
    core.update(servo_model=type(act).__name__,kp=float(act.kp),max_pwm=float(act.max_pwm),
                motor_supply_v=float(act.vin),supply_drop_ohm=b.bam.vin_drop_resistance,
                supply_floor_v=b.bam.vin_min)
    return core

def setup(mode,target):
    mission.CPU=CPU
    mission.OUT=target
    mission.new_plant=lambda form:prepare(form,mode)
    mission.verify_plant=model_report

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=MODES)
    parser.add_argument('form',choices=('walk','roll'))
    parser.add_argument('--label',choices=('first','repeat','third'),default='first')
    args=parser.parse_args()
    for i in range(3):
        if memory()['available_mb']<2410:
            raise MemoryError(memory())
        if i<2:
            time.sleep(1.)
    target=HERE/'runs'/args.mode/args.label
    target.mkdir(parents=True,exist_ok=True)
    if (target/(args.form+'.json')).exists():
        raise FileExistsError('Keep old trials. Select a different label.')
    setup(args.mode,target)
    mission.single(args.form)
    f=target/(args.form+'.json')
    results=json.loads(f.read_bytes())
    results.update(mode=args.mode,trial=args.label,
        compensation_input_sha256={str(p):mission.digest(p) for p in
             [Path(__file__),Path(feetech.__file__),Path(bam_mj.__file__)]})
    mission.save(f,results)
    print('MODEL',results['model'],flush=True)

if __name__=='__main__':
    main()

