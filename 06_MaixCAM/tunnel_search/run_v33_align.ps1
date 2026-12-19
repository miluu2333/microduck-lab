# Re-run the station-alignment fault matrix on the current sources, then audit it.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$root = 'output/v33_align'
if (Test-Path $root) { throw "use a fresh output directory: $root" }

$flags = @('--startup', '--reframe', '--support-odom', '--lean-recheck', '--align', '--station-pulse', '15')
$cases = @(
    @{ name = 'clear';                   extra = @() },
    @{ name = 'hide_plate';              extra = @('--fault', 'hide_plate') },
    @{ name = 'station_depth_dropout';   extra = @('--fault', 'station_depth_dropout') }
)

for ($i = 0; $i -lt $cases.Count; $i += 2) {
    $batch = $cases[$i..([Math]::Min($i + 1, $cases.Count - 1))]
    $procs = @()
    foreach ($c in $batch) {
        $argv = @('branch_patrol.py') + $flags + $c.extra + @('--out', "$root/$($c.name)")
        $procs += Start-Process -FilePath 'python' -ArgumentList $argv `
            -RedirectStandardOutput "$root/$($c.name).stdout" `
            -RedirectStandardError "$root/$($c.name).stderr" -PassThru -NoNewWindow
    }
    foreach ($p in $procs) { $p.WaitForExit() }
}

$summary = foreach ($c in $cases) {
    [pscustomobject]@{ case = $c.name; has_result = (Test-Path "$root/$($c.name)/result.json") }
}
$summary | Format-Table -AutoSize

python station_align_audit.py $root
exit $LASTEXITCODE
