# Runs the whole pipeline (or part of it). Examples:
#   .\run_pipeline.ps1                      # all stages, skipping finished ones
#   .\run_pipeline.ps1 -Stage check         # one stage
#   .\run_pipeline.ps1 -From qat -Force     # rerun from QAT onwards
#   .\run_pipeline.ps1 -EnvFile .\pipeline_416.env
param(
    [string]$Stage = 'all',
    [string]$EnvFile = '',
    [string]$From = '',
    [string]$To = '',
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
# Prefer the dedicated YOLO26 environment in this folder; fall back to brevitas_int8_kvasir\.venv
$py = Join-Path $here '.venv_y26\Scripts\python.exe'
if (-not (Test-Path $py)) { $py = Join-Path (Split-Path $here -Parent) '.venv\Scripts\python.exe' }
if (-not (Test-Path $py)) { throw "Python not found: $py" }
Write-Host "Python: $py"
if (-not $EnvFile) { $EnvFile = Join-Path $here 'pipeline.env' }
$argv = @((Join-Path $here 'pipeline.py'), $Stage, '--env', $EnvFile)
if ($From) { $argv += @('--from', $From) }
if ($To) { $argv += @('--to', $To) }
if ($Force) { $argv += '--force' }
$env:PYTHONIOENCODING = 'utf-8'
& $py @argv
exit $LASTEXITCODE
