$ErrorActionPreference='Stop'
$jobs=[ordered]@{
 speed='实测79项尚有1错，test_stage_shape_matches_the_reference，ValueError: level 9 outside SPEED_TARGETS_MPS。修正分级和最后一级，检查边界，不得删测试或声称实测。'
 judge='实测32项尚有1错：test_perfect_lap_on_real_route_passes，巡航段 CV=0.03419568536694602，峰峰差 1.9600302739337772 m/s。排查末帧短间隔、真实水平路线与弧长投影、重复采样的根因，禁止放宽门槛，保留反例。'
 unity='实测指定 MICRODUCK_UNITY_LAP=../../unity_track/unity_track0_lap.npz 后 test_speed_profile_bounds_and_shapes 失败：limit 超过 curvature_cap；排查 V_MIN 与曲率矛盾。APP_ROOT 应是 rl_v1 的上两级而非一级。确保加载正确原始文件，不能跳过。'
 vision='实测49项3失败5错误。_update_ring末尾重复代码 narrow_now 未定义。起点(-0.28,4.19,+pi/2)误报error=-0.215、tangent=-0.3769。修正拟合、丢线恢复和单边，提升起步稳定性。修复测试thin_sliver、wide_throat、determinism、prior fork、far_only。只允许写team/vision3/，读取team/vision/vision.py、test_vision.py后在新目录交修复版。'
}
$cli='D:\DSH\resources\runtime\cli\bin\dsh.cmd'
foreach($key in $jobs.Keys){
 $target=if($key -eq 'vision'){'vision3'}else{$key}
 $dir=Join-Path $PWD "team\$target"
 if(!(Test-Path $dir)){New-Item -ItemType Directory -Path $dir|Out-Null}
 $id=(gc "team/$key/events.ndjson" -First 1|ConvertFrom-Json).sessionId
 if($id -notmatch '^session-[a-f0-9-]+$'){throw 'bad session'}
 $resume=if($key -eq 'vision'){''}else{"--session-id $id"}
 $task="第三轮实测退回，请立即修复。仅在team/$target/内写代码、单测、ACK3.md、REVIEW3.md。只用内建文件工具，不用shell、不联网、不改系统、不上机、不读凭据/无关文件。先确认再分块写代码。不以报告替代修改。"+$jobs[$key]
 $task | Set-Content -Encoding utf8 "$dir\REWORK3.md"
 $arg="/d /c `"`"$cli`" headless --json $resume --permission-mode workspace-write --approval-policy never `"Read team/$target/REWORK3.md and implement fixes now. File tools only. Write team/$target/ACK3.md then code.`"`""
 $p=Start-Process -WindowStyle Hidden -FilePath $env:ComSpec -ArgumentList $arg -WorkingDirectory $PWD -RedirectStandardOutput "$dir\review3.ndjson" -RedirectStandardError "$dir\review3.stderr.log" -PassThru
 "$target $($p.Id)" |Tee-Object -FilePath team/dispatch3.txt -Append
}
