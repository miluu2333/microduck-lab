"""Use the existing local simulator without editing it or writing bytecode there."""
from pathlib import Path
import sys

APP = Path(__file__).resolve().parents[3] / 'MicroDuck/15_双形态具身控制'
if not (APP/'plant.py').is_file():
    raise FileNotFoundError(f'Cannot locate the existing MuJoCo console under {APP}')
sys.dont_write_bytecode = True
if str(APP) not in sys.path:
    sys.path.insert(0,str(APP))
