@echo off
REM 打开 MicroDuck 的 MuJoCo 3D 模型（不跑策略，可以自由旋转/平移/拖动关节）
REM MuJoCo 没有独立安装包，它是 Python 库，装在项目的虚拟环境里。
REM 用法：双击本文件。想换模型，把 XML 路径改成下面 MODEL 即可。

setlocal
set HERE=%~dp0
set MODEL=%HERE%..\01_官方仓库\microduck_rl\src\mjlab_microduck\robot\microduck\scene.xml

if not exist "%MODEL%" (
  echo 找不到模型文件：
  echo   %MODEL%
  pause
  exit /b 1
)

echo 正在打开 MuJoCo 查看器...
echo   左键拖动=旋转   右键/中键=平移   滚轮=缩放
echo   在左侧面板可以展开 body / joint / actuator，拖动滑块看关节
echo   关窗口即可退出
"%HERE%.venv312\Scripts\python.exe" -m mujoco.viewer --mjcf "%MODEL%"

endlocal
