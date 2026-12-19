@echo off
setlocal
REM MuJoCo Studio (official desktop build 4.0.1).
REM IMPORTANT: MuJoCo's XML parser cannot open paths containing Chinese
REM characters (ParseXML: Error opening file), so models have to be passed
REM through the ASCII junction  D:\MicroDuckSim  ->  ...\07_本地仿真
set "MJ=%~dp0mujoco-official"
set "MODEL=D:\MicroDuckSim\_variants\model\scene.xml"
if not exist "%MJ%\bin\mujoco_studio.exe" goto :nofound
if not "%~1"=="" (
  start "" "%MJ%\bin\mujoco_studio.exe" %*
  exit /b 0
)
if exist "%MODEL%" (
  start "" "%MJ%\bin\mujoco_studio.exe" --model_file "%MODEL%"
  exit /b 0
)
start "" "%MJ%\bin\mujoco_studio.exe"
exit /b 0
:nofound
echo [ERROR] mujoco_studio.exe not found under %MJ%
pause
