@echo off
setlocal
pushd "%~dp0"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set GIT_CONFIG_GLOBAL=%~dp0patches\gitconfig
set PATH=%~dp0tools\cmake-3.31.6-py3-none-win_amd64\cmake\data\bin;%~dp0tools\ninja-1.13.2-py3-none-win_amd64\ninja-1.13.2.data\scripts;%PATH%
if not exist "D:\mjstudio-build" mkdir "D:\mjstudio-build"
cmake -S "%~dp0src" -B "D:\mjstudio-build" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DBUILD_SHARED_LIBS=OFF ^
  -DMUJOCO_USE_FILAMENT=ON ^
  -DMUJOCO_BUILD_EXAMPLES=OFF ^
  -DMUJOCO_BUILD_SIMULATE=OFF ^
  -DMUJOCO_BUILD_TESTS=OFF ^
  -DMUJOCO_TEST_PYTHON_UTIL=OFF ^
  -DMUJOCO_WITH_USD=OFF ^
  -DMUJOCO_BUILD_STUDIO=ON ^
  -DFILAMENT_SKIP_SAMPLES=ON ^
  -DMJSTUDIO_FILAMENT_DIR="D:/mjstudio-deps/filament" ^
  > "D:\mjstudio-build\configure.log" 2>&1
echo EXITCODE=%ERRORLEVEL% >> "D:\mjstudio-build\configure.log"
popd
