"""Local runtime selection. No installs, network, board or serial imports."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
APP = ROOT / "06_MaixCAM" / "device" / "microduck_app"
SIM = ROOT / "07_本地仿真"
DEEP = ROOT / "14_深度视觉建图"
SPEECH = ROOT / "06_MaixCAM" / "tunnel_search"
PY312 = SIM / ".venv312" / "Scripts" / "python.exe"


def enable(path):
    path = str(path)
    if path not in sys.path and Path(path).is_dir():
        sys.path.append(path)


enable(APP)
enable(DEEP)
if sys.version_info[:2] == (3, 12):
    enable(DEEP / ".venv" / "Lib" / "site-packages")
    enable(SIM / ".venv312" / "Lib" / "site-packages")


def speech_path():
    if sys.version_info[:2] == (3, 12):
        enable(SPEECH / ".venv-asr" / "Lib" / "site-packages")

