"""Run with offline Python -B in this folder. No device access."""
from pathlib import Path
import math,sys,time,json
HERE=Path(__file__).resolve().parent
APP=Path("D:/资料/MicroDuck/15_双形态具身控制")
OLD=HERE.parent/"line_precision"
sys.path[:0]=[str(APP),str(OLD)]
import duck_env
import arena,plant,mujoco as mj,cv2
import numpy as np
from precision_lap import projection,tangent,wrap,L
from precision_stop import PrecisionStop,MeasuredPolicy,Frame

