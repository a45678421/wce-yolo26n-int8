# v10c overnight run (v10b + MIXUP 0 + bleeding oversampling x2) on the 5070. Usage, from any folder:
#   powershell -ExecutionPolicy Bypass -File <v10 tools folder>\run_v10c_night.ps1
# Everything is logged to D:\Downloads\v10\v10c_night_log.txt
# Steps: copy tools -> pipeline v10c (data, FP32, QAT, fold, export, eval) -> compare v9b / v10b / v10c

$Tools = $PSScriptRoot
$Root  = 'D:\kvasir-capsule-labeled-images'
$P     = "$Root\labelled_images\quantization\brevitas_int8_kvasir\yolo26n_merged_pipeline"
$DS    = "$Root\labelled_images\images\datasets"
$V10   = "$DS\gi_bleeding_polyp_wce_seeai_v10bpolyp_20261202"
$Log   = 'D:\Downloads\v10\v10c_night_log.txt'

New-Item -ItemType Directory -Force (Split-Path $Log) | Out-Null
Start-Transcript -Path $Log -Append | Out-Null
function Step($m) { Write-Host "`n===== $(Get-Date -Format 'MM-dd HH:mm:ss')  $m =====" }
function Fail($m) { Write-Host "`n!!!!! STOP: $m"; Stop-Transcript | Out-Null; exit 1 }

Set-Location $P
$Py = if (Test-Path "$P\.venv_y26\Scripts\python.exe") { "$P\.venv_y26\Scripts\python.exe" } else { "$P\..\.venv\Scripts\python.exe" }
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Write-Host "python = $Py"
if (-not (Test-Path "$V10\manifest.csv")) { Fail "$V10 not found (v10c uses the v10b dataset)" }

Step '1) copy v10c tools (backup current pipeline.py once)'
if (-not (Test-Path .\pipeline_before_v10c.py)) { Copy-Item .\pipeline.py .\pipeline_before_v10c.py }
foreach ($f in 'pipeline.py','style_aug.py','pipeline_v10c.env','eval_image_level.py','polyp_recall_by_size.py') {
    if (-not (Test-Path "$Tools\$f")) { Fail "$Tools\$f missing" }
    Copy-Item "$Tools\$f" . -Force
}

Step '2) data stage only: check the bleeding oversampling line'
.\run_pipeline.ps1 -EnvFile .\pipeline_v10c.env -To data
if ($LASTEXITCODE -ne 0) { Fail 'data stage failed (see runs\merged_v10c_mix0_bleed2_800\logs\data.log)' }
Get-Content runs\merged_v10c_mix0_bleed2_800\data.done.json -Encoding UTF8 | Select-String 'bleed|train_' | ForEach-Object { "$_" }
if (-not (Test-Path runs\merged_v10c_mix0_bleed2_800\_runtime\lists\train_oversampled.txt)) { Fail 'train_oversampled.txt not written - is the new pipeline.py in place?' }

Step '3) pipeline v10c: FP32 -> QAT -> fold -> export -> eval'
.\run_pipeline.ps1 -EnvFile .\pipeline_v10c.env
if ($LASTEXITCODE -ne 0) { Fail 'pipeline v10c failed (see runs\merged_v10c_mix0_bleed2_800\logs). Rerunning this script continues from the failed stage' }

Step '4) image-level compare v9b / v10b / v10c on the v10b dataset + polyp recall by size'
$envs = @('--env', '.\pipeline_v10b.env', '--env', '.\pipeline_v10c.env')
$runs = @('--run', 'v10b=runs\merged_v10b_pgsf_nogain_800', '--run', 'v10c=runs\merged_v10c_mix0_bleed2_800')
if (Test-Path .\pipeline_v9b_mosaic.env) {
    $envs = @('--env', '.\pipeline_v9b_mosaic.env') + $envs
    $runs = @('--run', 'v9b=runs\merged_v9b_v8fp32_qatlr1e6_mosaic') + $runs
}
& $Py eval_image_level.py @envs --dataset $V10 --out runs\compare_v9b_v10b_v10c 2>&1 | ForEach-Object { "$_" }
& $Py polyp_recall_by_size.py --dataset $V10 @runs --out runs\compare_v9b_v10b_v10c\polyp_recall_by_size.md 2>&1 | ForEach-Object { "$_" }

Step 'ALL DONE'
Stop-Transcript | Out-Null
