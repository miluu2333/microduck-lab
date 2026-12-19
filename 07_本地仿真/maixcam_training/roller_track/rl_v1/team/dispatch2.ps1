$ErrorActionPreference='Stop'
$jobs=[ordered]@{
speed='主控测试出现18个 ValueError: the table must start at drive 0。analytic() 首节点从 deadband 开始却要求0。修正正反插值含零点和死区，保留约束和测试。去掉把0.6虚拟对应2.60m/s当成实测的可能；提供对齐真实数据的课程接口。'
judge='主控回归3项失败：test_no_vision_declaration_fails、test_off_road_shift_fails_mask、test_perfect_lap_on_real_route_passes。严格要求视觉声明和逐帧有效性，不得因早退漏报越界；查采样终点差分和终点重复，核对二维49.415546米。禁止放宽门槛、删测试或替换原赛道。'
vision='起点(-0.28,4.19,+pi/2)直道，视觉测得offset=-0.228,tangent=-0.707,方向-0.137，核查透视和单边，给出起点回归测试。写独立 fast_camera.py 批量 torch 向量化渲染及取线，512-1024环境，避免逐像素遍历和CPU同步；真值仅渲染。'
unity='优先修复真实集成问题：body可能返回None，hfield base为正厚度不是抬高地面；轮胎不是left_foot_collision。检查command初始化早于action_manager、机器人有4个passive轮、视觉不能泄漏真值，给一个使用现有roller_env.make_cfg的真实短测脚本。'
domain='已有真实16世界通过低摩擦检查。下一任务：为1024环境优化随机化重置，消除env_ids.tolist()及重复分配；轮轴和路面独立采样，新增干湿交替混合批次，单测部分reset和防串扰。'
gait='当前128世界训练采样慢。针对512/1024世界检查热路径同步、奖励空转和方向，写 team/gait/fast_gait.py 纯张量、无逐环境循环的等价版本及数值对拍；检查轮子正方向和角速度单位，保留四轮支持、抑制相机抖动。'
}
$cli='D:\DSH\resources\runtime\cli\bin\dsh.cmd'
foreach($key in $jobs.Keys){
 $dir=Join-Path $PWD "team\$key"
 $id=(gc "$dir\events.ndjson" -First 1|ConvertFrom-Json).sessionId
 if($id -notmatch '^session-[a-f0-9-]+$'){throw 'bad session'}
 $task="第二轮紧急验收，当前工作目录rl_v1。上轮完成状态不等于验收。只写 team/$key/ 下文件。只使用内建文件工具，不调用shell、不读凭据和无关内容、不联网、不改系统、不运行训练、不碰其他组或集成目录。先写ACK2.md再立刻改代码，分小块写，每次不超过120行。主控执行测试，不得声称已实测。交付REVIEW2.md列实际修改、复现测试与剩余风险。具体问题："+$jobs[$key]
 $task | Set-Content -Encoding utf8 "$dir\REWORK.md"
 $arg="/d /c `"`"$cli`" headless --json --session-id $id --permission-mode workspace-write --approval-policy never `"Read team/$key/REWORK.md now. Do this second task immediately. Use only file tools. Write team/$key/ACK2.md then implement, no shell.`"`""
 $p=Start-Process -WindowStyle Hidden -FilePath $env:ComSpec -ArgumentList $arg -WorkingDirectory $PWD -RedirectStandardOutput "$dir\review2.ndjson" -RedirectStandardError "$dir\review2.stderr.log" -PassThru
 "$key $id $($p.Id)" |Tee-Object -FilePath team/dispatch2.txt -Append
}
