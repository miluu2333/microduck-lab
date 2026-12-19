@echo off
REM ? WSL2 ??? mjlab ???train_wsl.bat Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 2048
wsl -d Ubuntu-22.04 -- bash -c "bash /home/USER/microduck_rl/train.sh %*"
if errorlevel 1 pause