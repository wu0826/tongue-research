param(
    [Parameter(Mandatory = $true)][string]$PythonPath,
    [Parameter(Mandatory = $true)][string]$NodePath,
    [Parameter(Mandatory = $true)][string]$ArtifactScratch,
    [Parameter(Mandatory = $true)][string]$OutputPath,
    [string]$ConfigPath = 'configs/constitution_ensemble_v1.yaml'
)

$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$repoPath = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repoPath

function Invoke-ExperimentStep {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    $stepCode = $LASTEXITCODE
    if ($stepCode -ne 0) {
        throw "Experiment step failed with code ${stepCode}: $($Arguments -join ' ')"
    }
}

try {
    Invoke-ExperimentStep -Executable $PythonPath -Arguments @(
        '-u', 'scripts/run_constitution_ensemble.py', 'development', '--config', $ConfigPath
    )
    Invoke-ExperimentStep -Executable $PythonPath -Arguments @(
        '-u', 'scripts/run_constitution_ensemble.py', 'test', '--config', $ConfigPath
    )
    Invoke-ExperimentStep -Executable $PythonPath -Arguments @(
        '-u', 'scripts/report_constitution_ensemble.py', 'assemble', '--output', $OutputPath
    )
    Invoke-ExperimentStep -Executable $NodePath -Arguments @(
        'scripts/export_constitution_ensemble.mjs', $OutputPath, $ArtifactScratch
    )
    Invoke-ExperimentStep -Executable $PythonPath -Arguments @(
        '-u', 'scripts/report_constitution_ensemble.py', 'verify', '--output', $OutputPath
    )
    exit 0
}
catch {
    [Console]::Error.WriteLine($_.ToString())
    exit 1
}
