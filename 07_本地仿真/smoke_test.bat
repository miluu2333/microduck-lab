@echo off
setlocal
set HERE=%~dp0
if exist "%HERE%.venv312\Scripts\python.exe" (
  "%HERE%.venv312\Scripts\python.exe" "%HERE%smoke_test.py" %*
) else (
  "%HERE%.venv\Scripts\python.exe" "%HERE%smoke_test.py" %*
)
endlocal
