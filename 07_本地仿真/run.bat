@echo off
REM 启动 MicroDuck 本地仿真：加载官方 velstand 策略，方向键控制。
REM 用法：run.bat            默认用 .venv312（带 BAM，物理更真）
REM       run.bat --no-bam   用 3.13 环境（BAM 装不了，执行器偏弱）
setlocal
set HERE=%~dp0

if exist "%HERE%.venv312\Scripts\python.exe" (
  set PY=%HERE%.venv312\Scripts\python.exe
  set BAMFLAG=
) else (
  set PY=%HERE%.venv\Scripts\python.exe
  set BAMFLAG=--no-bam
)

REM run_policy.py 里的 MICRODUCK_XML 是相对仓库根目录的路径，必须切过去
cd /d "%HERE%..\01_官方仓库\microduck_rl"

"%PY%" "%HERE%run_policy.py" ^
  --walking "..\..\04_预训练策略\velstand.onnx" ^
  --new-cmd-obs %BAMFLAG% %*

endlocal
