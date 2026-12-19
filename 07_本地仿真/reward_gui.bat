@echo off
REM 奖励调参 GUI：滑块调奖励权重 → 一键训练 → 实时看 Mean reward 曲线
REM 双击后会自动打开浏览器；关掉这个黑窗口即停止服务。

setlocal
set HERE=%~dp0
set PY=%HERE%.venv_unilab\Scripts\python.exe

if not exist "%PY%" (
  echo 没找到环境：%PY%
  echo 先按 07_本地仿真\UniLab验证.md 的步骤装好 UniLab。
  pause
  exit /b 1
)

start "" http://127.0.0.1:8770
"%PY%" "%HERE%reward_gui\app.py"

endlocal
