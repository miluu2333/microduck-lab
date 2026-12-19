# One-command desktop acceptance demo for the two-branch tunnel search.
# Runs source tests, then the nine-cell matrix (fixed / yaw3 / east5 x B / A / absent),
# then the perturbation audit. Exit code 0 only if the tests pass and every cell passes.
#
#   powershell -ExecutionPolicy Bypass -File .\run_demo.ps1
#   powershell -ExecutionPolicy Bypass -File .\run_demo.ps1 -Root output/demo-20261210-2010
#
param(
    [string]$Root = ('output/demo-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

Write-Host "== source tests"
python -m unittest discover -q
if ($LASTEXITCODE -ne 0) { throw 'source tests failed' }

if (Test-Path $Root) { throw "use a fresh output root: $Root" }

Write-Host "== ten-scenario task matrix"
python scenarios_check.py --out (Join-Path $Root 'scenarios')
if ($LASTEXITCODE -ne 0) { throw 'scenario matrix failed' }

# Winner configuration: v15 station-adjust budgets plus the return-leg steering gain (v16).
$common = @('--early-steer', '--adjust-turn-ticks', '200', '--adjust-walk-pulses', '3', '--early-steer-return')
$cells = @(
    @{ v = 'fixed'; f = 'B';      extra = @() },
    @{ v = 'fixed'; f = 'A';      extra = @() },
    @{ v = 'fixed'; f = 'absent'; extra = @() },
    @{ v = 'yaw3';  f = 'B';      extra = @('--drift-rescan', '--start-yaw-deg', '3') },
    @{ v = 'yaw3';  f = 'A';      extra = @('--drift-rescan', '--start-yaw-deg', '3') },
    @{ v = 'yaw3';  f = 'absent'; extra = @('--drift-rescan', '--start-yaw-deg', '3') },
    @{ v = 'east5'; f = 'B';      extra = @('--drift-rescan', '--east-delta', '0.05') },
    @{ v = 'east5'; f = 'A';      extra = @('--drift-rescan', '--east-delta', '0.05') },
    @{ v = 'east5'; f = 'absent'; extra = @('--drift-rescan', '--east-delta', '0.05') }
)

# Four concurrent simulations keep memory under ~3 GB; each cell takes 6-12 minutes.
for ($i = 0; $i -lt $cells.Count; $i += 4) {
    $batch = $cells[$i..([Math]::Min($i + 3, $cells.Count - 1))]
    $procs = @()
    foreach ($c in $batch) {
        $dir = Join-Path $Root ($c.v + '\' + $c.f)
        $argv = @('two_branch_search.py', '--fixture', $c.f, '--out', ($Root + '/' + $c.v + '/' + $c.f)) + $common + $c.extra
        Write-Host "run $($c.v)/$($c.f)"
        $procs += Start-Process -FilePath 'python' -ArgumentList $argv `
            -RedirectStandardOutput (Join-Path $Root ($c.v + '_' + $c.f + '.stdout')) `
            -RedirectStandardError (Join-Path $Root ($c.v + '_' + $c.f + '.stderr')) -PassThru -NoNewWindow
    }
    foreach ($p in $procs) { $p.WaitForExit() }
}

Write-Host "== perturbation audit"
python perturbation_audit.py $Root
$audit = $LASTEXITCODE
Write-Host "== evidence page"
python matrix_page.py --matrix $Root --out (Join-Path $Root 'page')
Write-Host "audit exit $audit (0 = all nine cells passed, 2 = some cell did not)"
exit $audit
