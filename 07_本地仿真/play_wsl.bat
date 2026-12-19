@echo off
REM ? WSL2 ??? mjlab play?????? http://localhost:8080?
wsl -d Ubuntu-22.04 -- bash -c "bash /home/USER/microduck_rl/play.sh %*"
if errorlevel 1 pause