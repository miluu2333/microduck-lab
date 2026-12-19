@echo off
setlocal
pushd "%~dp0"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set GIT_CONFIG_GLOBAL=%~dp0patches\gitconfig
set PATH=%~dp0tools\cmake-3.31.6-py3-none-win_amd64\cmake\data\bin;%~dp0tools\ninja-1.13.2-py3-none-win_amd64\ninja-1.13.2.data\scripts;%PATH%
cmake --build "D:\mjstudio-build" --parallel 12 > "D:\mjstudio-build\build.log" 2>&1
echo EXITCODE=%ERRORLEVEL% >> "D:\mjstudio-build\build.log"
popd
