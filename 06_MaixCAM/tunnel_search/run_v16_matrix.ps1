# v16 matrix: v15 budgets + the return-leg steering gain, run four cells at a time.
# Exit code 2 from two_branch_search.py means "sample not accepted"; keep going.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$root = 'output/generalization_v16'

$common = @('--early-steer', '--adjust-turn-ticks', '200', '--adjust-walk-pulses', '3', '--early-steer-return')
$cells = @(
    @{ v = 'fixed'; f = 'B';      extra = @() },
    @{ v = 'fixed'; f = 'A';      extra = @() },
    @{ v = 'fixed'; f = 'absent'; extra = @() },
    @{ v = 'yaw3';  f = 'B';      extra = @('--drift-rescan', '--start-yaw-deg', '3') },
    @{ v = 'yaw3';  f = 'A';      extra = @('--drift-rescan', '--start-yaw-deg', '3') },
    @{ v = 'yaw3';  f = 'absent'; extra = @('--drift-rescan', '--start-yaw-deg', '3') },
    @{ v = 'east5'; f = 'B';      extra = @('--drift-rescan', '--east-delta', '0.05') },
    @{ v = 'east5'; f = 'absent'; extra = @('--drift-rescan', '--east-delta', '0.05') }
)

for ($i = 0; $i -lt $cells.Count; $i += 4) {
    $batch = $cells[$i..([Math]::Min($i + 3, $cells.Count - 1))]
    $procs = @()
    foreach ($c in $batch) {
        $dir = Join-Path $root ($c.v + '\' + $c.f)
        if (Test-Path (Join-Path $dir 'result.json')) { Write-Host "skip (exists): $($c.v)/$($c.f)"; continue }
        $argv = @('two_branch_search.py', '--fixture', $c.f, '--out', ($root + '/' + $c.v + '/' + $c.f)) + $common + $c.extra
        $out = Join-Path $root ($c.v + '\' + $c.f + '.stdout')
        $err = Join-Path $root ($c.v + '\' + $c.f + '.stderr')
        $procs += Start-Process -FilePath 'python' -ArgumentList $argv `
            -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -NoNewWindow
    }
    foreach ($p in $procs) { $p.WaitForExit() }
}

$summary = foreach ($c in $cells) {
    $r = Join-Path $root ($c.v + '\' + $c.f + '\result.json')
    [pscustomobject]@{ cell = ($c.v + '/' + $c.f); result = (Test-Path $r) }
}
$summary | Format-Table -AutoSize
