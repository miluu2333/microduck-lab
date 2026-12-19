$ErrorActionPreference = 'SilentlyContinue'
$root = 'D:\mjlab_runs\logs\rsl_rl\oneleg'
$playExe = 'D:\mjlab_win\Scripts\play.exe'
$outLog = 'D:\资料\MicroDuck\07_本地仿真\_live_play.log'
$last = ''

while ($true) {
    $runDir = Get-ChildItem $root -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($runDir) {
        $ckpt = Get-ChildItem $runDir.FullName -Filter 'model_*.pt' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if ($ckpt -and $ckpt.FullName -ne $last) {
            Get-Process play | ForEach-Object { & taskkill /PID $_.Id /T /F | Out-Null }
            Start-Sleep -Seconds 2
            Start-Process -FilePath $playExe -ArgumentList @('Mjlab-OneLeg-Flat-MicroDuck','--checkpoint-file',$ckpt.FullName,'--num-envs','1','--viewer','native') -WorkingDirectory 'D:\mjlab_runs' -RedirectStandardOutput $outLog -WindowStyle Normal
            $last = $ckpt.FullName
        }
    }
    Start-Sleep -Seconds 20
}
