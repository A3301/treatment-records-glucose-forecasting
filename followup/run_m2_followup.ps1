[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Repo,
    [Parameter(Mandatory)][string]$Processed,
    [Parameter(Mandatory)][string]$Archive,
    [Parameter(Mandatory)][string]$RunFolder,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$src = (Resolve-Path -LiteralPath $Repo).Path
$inputs = (Resolve-Path -LiteralPath $Processed).Path
$raw = (Resolve-Path -LiteralPath $Archive).Path
$dest = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RunFolder)
foreach ($root in @($src, $inputs)) {
    $prefix = $root.TrimEnd('\','/') + [IO.Path]::DirectorySeparatorChar
    if ($dest.Equals($root, 'OrdinalIgnoreCase') -or $dest.StartsWith($prefix, 'OrdinalIgnoreCase')) {
        throw 'Choose a run directory outside the input directories.'
    }
}
$scratch = Join-Path $dest 'data/processed'
$results = Join-Path $dest 'aggregate'
$scriptPath = Join-Path $PSScriptRoot 'm2_followup.py'
$common = @('--repo',$src,'--processed',$inputs,'--archive',$raw,'--scratch',$scratch,'--out',$results,'--threads','1')
$previousBytecode = $env:PYTHONDONTWRITEBYTECODE
$previousOmp = $env:OMP_NUM_THREADS
$previousBlas = $env:OPENBLAS_NUM_THREADS
$previousMkl = $env:MKL_NUM_THREADS
function Invoke-Analysis([string[]]$Arguments) {
    & $Python $scriptPath @common @Arguments
    if ($LASTEXITCODE -ne 0) { throw ('Failed: ' + ($Arguments -join ' ')) }
}
try {
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:OMP_NUM_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    Invoke-Analysis @('prepare')
    Invoke-Analysis @('ridge-reproduction')
    for ($fold = 0; $fold -lt 5; $fold++) {
        Invoke-Analysis @('tabular','--fold',"$fold")
        Invoke-Analysis @('ode','--fold',"$fold")
        Invoke-Analysis @('weight-matched','--fold',"$fold")
    }
    foreach ($task in @('tab-aggregate','ode-aggregate','weight-aggregate','verify')) {
        Invoke-Analysis @($task)
    }
} finally {
    $env:PYTHONDONTWRITEBYTECODE = $previousBytecode
    $env:OMP_NUM_THREADS = $previousOmp
    $env:OPENBLAS_NUM_THREADS = $previousBlas
    $env:MKL_NUM_THREADS = $previousMkl
}
