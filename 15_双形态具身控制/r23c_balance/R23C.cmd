@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "PY=.venv\Scripts\python.exe"
if /i "%~1"=="setup" goto setup
if not exist "%PY%" (
  echo Run R23C.cmd setup first.
  exit /b 1
)
"%PY%" -B h4.py %*
exit /b %errorlevel%

:setup
if exist "%PY%" goto deps
py -3.12 -c "import sys; assert sys.maxsize > 2**32" >nul 2>nul
if not errorlevel 1 (
  py -3.12 -m venv .venv || exit /b 1
  goto deps
)
python -c "import sys; assert sys.version_info[:2]==(3,12) and sys.maxsize>2**32" >nul 2>nul
if not errorlevel 1 (
  python -m venv .venv || exit /b 1
  goto deps
)
echo Python 3.12 x64 required. For an existing uv install use: uv venv --seed --python 3.12 .venv
exit /b 1

:deps
"%PY%" -c "import sys; assert sys.version_info[:2]==(3,12) and sys.maxsize>2**32, 'Use Python 3.12 x64'" || exit /b 1
"%PY%" -m pip --isolated --disable-pip-version-check --no-input install --index-url https://pypi.org/simple --only-binary=:all: -r requirements-replay.txt || exit /b 1
"%PY%" -m pip check || exit /b 1
"%PY%" -B h4.py check
exit /b %errorlevel%
