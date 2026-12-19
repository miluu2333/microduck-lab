@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0"
set "PYTHONUTF8=1"
set "DUCKPY="
for /d %%D in ("..\07_*") do if exist "%%~fD\.venv312\Scripts\python.exe" set "DUCKPY=%%~fD\.venv312\Scripts\python.exe"
if not defined DUCKPY set "DUCKPY=python"
"%DUCKPY%" -B -u launch.py --phone %*
if errorlevel 1 pause
popd
endlocal
