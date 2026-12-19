"""Launch another integer-gain trial at the revised 2260 MiB available-memory floor."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import compensate as bench
from setup740 import configure,memory
import time,json
from bam.feetech import actuator
from bam import mujoco as bam_mj
if __name__=='__main__':
    bench.CPU=configure()
    for _ in range(3):
        if memory()['available_mb']<2260:
            raise MemoryError(memory())
        time.sleep(.75)
    form='roll'
    target=bench.HERE/'runs'/'kp400'/'first'
    path=target/'roll.json'
    if path.exists():
        raise FileExistsError('Keep earlier trial')
    bench.setup('kp400',target)
    bench.mission.single(form)
    results=json.loads(path.read_bytes())
    results.update(mode='kp400',trial='first',
        compensation_input_sha256={str(p):bench.mission.digest(p) for p in
            [Path(__file__),Path(bench.__file__),Path(actuator.__file__),Path(bam_mj.__file__)]})
    bench.mission.save(path,results)

