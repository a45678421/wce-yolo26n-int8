# Copies src\*, configs\* and scripts\* of this repo, flattened, into one tools folder
# (the layout the night scripts and run_pipeline.ps1 expect: pipeline.py next to the .env files).
#   powershell -ExecutionPolicy Bypass -File scripts\export_tools.ps1 -Dest D:\Downloads\wce_tools_v10c
# Refuses a folder that already has runs\ (a live pipeline working folder) unless -Force:
# pipeline.py is re-read at every stage, so overwriting it during a run changes the later stages.
param(
    [Parameter(Mandatory = $true)][string]$Dest,
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
if ((Test-Path (Join-Path $Dest 'runs')) -and -not $Force) {
    throw "$Dest has a runs\ folder (pipeline working folder). Pick an empty folder, or add -Force when nothing is running there."
}
New-Item -ItemType Directory -Force $Dest | Out-Null
foreach ($d in 'src', 'configs', 'scripts') {
    Get-ChildItem (Join-Path $repo $d) -File | Where-Object { $_.Name -ne 'export_tools.ps1' } | ForEach-Object {
        Copy-Item $_.FullName $Dest -Force
        Write-Host "copied $d\$($_.Name)"
    }
}
$rev = (git -C $repo describe --tags --always --dirty) 2>$null
Set-Content -Path (Join-Path $Dest 'GIT_VERSION.txt') -Value "$rev" -Encoding UTF8
Write-Host "done: $Dest  (version $rev)"
