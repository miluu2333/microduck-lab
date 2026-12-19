@echo off
setlocal
set "MJ=%~dp0mujoco-official"
if not exist "%MJ%\bin\simulate.exe" goto :nofound
start "" "%MJ%\bin\simulate.exe" %*
exit /b 0
:nofound
echo [ERROR] simulate.exe not found under %MJ%
pause