import sys
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ANCHOR=HERE.parent/'dock_anchor'
sys.path.insert(0,str(ANCHOR))
from paths import LOCAL,PREC,configure,memory,precision_env
APP=precision_env.APP
VIN=7.40

