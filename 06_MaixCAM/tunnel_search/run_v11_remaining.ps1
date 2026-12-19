# Run the six v11 matrix cells that are still missing (same source hashes as the first three).
# Exit code 2 from two_branch_search.py means "sample not accepted", not a crash.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$root = 'output/generalization_v11'

$cells = @(
    @{ v = 'fixed'; f = 'B';      extra = @() },
    @{ v = 'fixed'; f = 'A';      extra = @() },
    @{ v = 'yaw3';  f = 'B';      extra = @('--drift-rescan', '--start-yaw-deg', '3') },
    @{ v = 'yaw3';  f = 'A';      extra = @('--drift-rescan', '--start-yaw-deg', '3') },
    @{ v = 'east5'; f = 'B';      extra = @('--drift-rescan', '--east-delta', '0.05') },
    @{ v = 'east5'; f = 'absent'; extra = @('--drift-rescan', '--east-delta', '0.05') }
)

$procs = @()
foreach ($c in $cells) {
    $dir = Join-Path $root ($c.v + '\' + $c.f)
    if (Test-Path (Join-Path $dir 'result.json')) { Write-Host "skip (exists): $($c.v)/$($c.f)"; continue }
    $out = Join-Path $root ($c.v + '\' + $c.f + '.stdout')
    $err = Join-Path $root ($c.v + '\' + $c.f + '.stderr')
    $argv = @('two_branch_search.py', '--fixture', $c.f, '--early-steer', '--out', ($root + '/' + $c.v + '/' + $c.f)) + $c.extra
    $procs += Start-Process -FilePath 'python' -ArgumentList $argv `
        -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -NoNewWindow
}

foreach ($p in $procs) { $p.WaitForExit() }
$summary = foreach ($c in $cells) {
    $r = Join-Path $root ($c.v + '\' + $c.f + '\result.json')
    [pscustomobject]@{ cell = ($c.v + '/' + $c.f); result = (Test-Path $r) }
}
$summary | Format-Table -AutoSize
