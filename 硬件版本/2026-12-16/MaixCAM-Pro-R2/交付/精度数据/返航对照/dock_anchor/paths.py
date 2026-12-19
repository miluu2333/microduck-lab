"""Read-only import of the shared FT measurement adapter and simulator."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
LOCAL=HERE.parent/'dock_local'
sys.path.insert(0,str(LOCAL))
from bootstrap import configure, memory, PREC, precision_env

