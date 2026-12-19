@echo off
REM MuJoCo Studio - web mode (pip build). UI opens at http://localhost:8080
REM The web UI is English only; use Edge/Chrome "translate this page" for Chinese.
REM Keep the minimized console window open while you use the page;
REM closing it stops the local server.
setlocal
set HERE=%~dp0
set MODEL=D:\MicroDuckSim\_variants\model\scene.xml
set STUDIO=%HERE%.venv312\Scripts\mujoco-studio.exe

if not exist "%STUDIO%" (
  echo [ERROR] %STUDIO% not found
  pause
  exit /b 1
)

start "MuJoCo Studio Web" /min "%STUDIO%" --gfx web --port 8080 --model "%MODEL%"
timeout /t 6 >nul
start "" http://localhost:8080

endlocal
