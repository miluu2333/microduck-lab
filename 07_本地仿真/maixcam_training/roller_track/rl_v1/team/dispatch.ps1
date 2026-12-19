$ErrorActionPreference='Stop'
$jobs=[ordered]@{
 gait='实现滑行步态和稳定性奖励模块。张量接口 gait_reward(env,batch) -> [N]，可直接在 roller_env.py 的 reward 叠加，另有 breakdown。防轮子空转/蹦跳/双脚同时腾空/身体及相机抖动/摔倒刷分，鼓励有效蹬滑和双轮支撑滑行，允许换重心、自然左右不对称、加速和转弯侧倾。校验实际实体接口，提供单测。'
 domain='实现域随机化模块 apply_domain(cfg,level,play=False) 在 make_cfg 返回前调用。重点实际低摩擦路面、轮胎和地面组合摩擦（避免 MuJoCo max 混合无效），轮轴阻力、质量质心、执行器延迟电压、推扰、IMU、动作偏差，复用已有项，支持低摩擦分阶段和逐环境验证采样确实生效。不能改变执行器额定上限。查阅 ../../train_mobility.py。'
 vision='实现可批量运行的 Unity 原赛道仿真视觉传感与闭环方向控制。读 ../../unity_track/evaluate_track_camera.py 、../vision.py、宽道提取器。用真实 road raster、height 生成相机图像后从图像提方向，不向控制器泄漏真值，头部补偿、环岛、丢线与延迟随机化，按局部 reset，注明尚未验证的限制。提供接口和单测。'
 unity='实现 Unity 原场景的轮滑 mjlab 物理模块：复用 ../../train_unity_track.py 和 ../../unity_track/unity_track0_lap.npz，碰撞高度场、真实坡道、分段初态/整圈初态、赛道偏差、局部进度、按局部地形高度跌倒/出界判断、课程及集成接口 apply_unity(cfg,...), 不改既有代码，不把真值作为最终视觉控制。'
 judge='实现独立整圈验收模块和伪轨迹单测，读取 ../../unity_track/unity_track0_lap.npz 和 json，按真实路线与 28 检查点顺序、过终点、全程路面掩码、跌倒、逆行、防跳点切弯、有效计时、真实地面里程，整圈路线长度/总秒数>=2m/s，另检查稳定巡航1s窗口、P10、波动；输出 JSON，拒绝无视觉或非真机动力学声明、缺帧和数据缺失；不要修改旧基线。'
 speed='实现独立高速推进课程模块：保持 61 维，不把0.6推进量当物理速度；0.15到2.2m/s物理速度目标逐级，给出与实际观测一致的唯一目标编码、打滑/停滞/超速防刷奖励、弯道按曲率及摩擦可行限速、主动减速到停、阶段保留与推进判据；参考 roller_course.py。输出纯 torch API、单测。'
}
$cli='D:\DSH\resources\runtime\cli\bin\dsh.cmd'
foreach($key in $jobs.Keys){
  $dir=Join-Path $PWD "team\$key"
  New-Item -ItemType Directory -Path $dir -ErrorAction Stop | Out-Null
  $task="你是DeepSeek Harness并行工程组的 $key 子任务。目标：MaixCAM Duck被动轮滑在低摩擦Unity原赛道整圈均速达到2m/s、稳定巡航。工作目录为rl_v1，所有路径相对它。请先写 team/$key/STATUS.md 表示接单。只允许在 team/$key 内写新文件，主模块为 $key.py，测试 test_$key.py 和说明 README.md。其他组同时工作，不读其他组目录。不要用pwsh或shell（Windows ACL阻塞），仅用内建 read/glob/grep/write/edit 读项目相关源码并实际写代码，由我负责测试集成。禁止读取凭据、日志、修改系统、改上级文件、联网、上机或启动进程。如有原 HANDOFF 仅作为旧背景，本轮由主控统一训练。尽快交付代码，不虚报实测。任务："+$jobs[$key]
  $task | Set-Content -Encoding utf8 "$dir\TASK.md"
  $args="/d /c `"`"$cli`" headless --json --permission-mode workspace-write --approval-policy never `"Read team/$key/TASK.md now and implement that task in team/$key only. No shell tools. Use built-in file tools. Write STATUS.md there first.`"`""
  $p=Start-Process -WindowStyle Hidden -FilePath $env:ComSpec -ArgumentList $args -WorkingDirectory $PWD -RedirectStandardOutput "$dir\events.ndjson" -RedirectStandardError "$dir\stderr.log" -PassThru
  "$key $($p.Id)" | Tee-Object -FilePath team/dispatch.txt -Append
}
