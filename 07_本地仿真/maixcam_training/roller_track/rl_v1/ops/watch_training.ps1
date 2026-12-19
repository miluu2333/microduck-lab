# Wait for the current WSL roller training process to finish, then print a final snapshot.
$ErrorActionPreference = 'SilentlyContinue'
$r = 'D:\资料\MicroDuck\07_本地仿真\maixcam_training\roller_track\rl_v1'
$log = Join-Path $r 'ops\training_watch.log'
while ($true) {
    $out = & wsl.exe -d Ubuntu-22.04 -- pgrep -f train_roller.py 2>$null
    $running = ($LASTEXITCODE -eq 0) -and ($out -ne $null) -and ("$out".Trim() -ne '')
    Add-Content -Path $log -Value ("{0} {1}" -f (Get-Date -Format 'HH:mm:ss'), $(if ($running) { 'RUNNING' } else { 'DONE' }))
    if (-not $running) { break }
    Start-Sleep -Seconds 30
}
Write-Output ("watch ended: " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
& wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/资料/MicroDuck/07_本地仿真/maixcam_training/roller_track/rl_v1/ops/monitor_status.sh
$latest = Get-ChildItem (Join-Path $r 'runs') -Directory | Where-Object { $_.Name -like 'scale*' } | Sort-Object Name -Descending | Select-Object -First 1
if ($latest) {
    Write-Output ("run=" + $latest.Name)
    $tail = Get-Content (Join-Path $latest.FullName 'train.log') -Encoding UTF8 -Tail 30
    if ($tail) { Write-Output ($tail -join "`n") }
}
