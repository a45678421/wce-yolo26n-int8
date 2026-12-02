# v10b overnight run (v10 + PolypGen single frames, colour-gain aug off) (5070). Usage, from the yolo26n_merged_pipeline folder:
#   powershell -ExecutionPolicy Bypass -File <v10 tools folder>\run_v10_night.ps1
# Everything is logged to D:\Downloads\v10\v10b_night_log.txt
# Steps: extract PolypsSet -> copy v10 tools -> make_v10 dry-run + build -> verify -> pipeline (FP32, QAT, fold, export, eval) -> compare with v9b

$Tools = $PSScriptRoot   # the folder this script is in (all v10 tool files must be next to it)
$Zip   = 'D:\Downloads\v10\PolypsSet.zip'
$Root  = 'D:\kvasir-capsule-labeled-images'
$P     = "$Root\labelled_images\quantization\brevitas_int8_kvasir\yolo26n_merged_pipeline"
$DS    = "$Root\labelled_images\images\datasets"
$PSet  = "$Root\external\PolypsSet"
$V8    = "$DS\gi_bleeding_polyp_wce_seeai_v8polyp_20261130"
$V10   = "$DS\gi_bleeding_polyp_wce_seeai_v10bpolyp_20261202"
$Log   = 'D:\Downloads\v10\v10b_night_log.txt'

Start-Transcript -Path $Log -Append | Out-Null
function Step($m) { Write-Host "`n===== $(Get-Date -Format 'MM-dd HH:mm:ss')  $m =====" }
function Fail($m) { Write-Host "`n!!!!! STOP: $m"; Stop-Transcript | Out-Null; exit 1 }

Set-Location $P
$Py = if (Test-Path "$P\.venv_y26\Scripts\python.exe") { "$P\.venv_y26\Scripts\python.exe" } else { "$P\..\.venv\Scripts\python.exe" }
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
# 2>&1 | ForEach-Object { "$_" } sends python output (stdout+stderr) into the transcript log
Write-Host "python = $Py"

Step '1) extract PolypsSet'
if (-not (Test-Path $Zip)) { Fail "$Zip not found" }
if (-not (Get-ChildItem $PSet -Recurse -Directory -Filter 'test2019' -ErrorAction SilentlyContinue | Select-Object -First 1)) {
    New-Item -ItemType Directory -Force $PSet | Out-Null
    & tar.exe -xf $Zip -C $PSet 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { Fail 'tar.exe extract failed' }
} else { Write-Host 'already extracted, skip' }
Get-ChildItem $PSet -Recurse -Directory -Depth 2 | Select-Object -First 15 FullName | Format-Table -HideTableHeaders | Out-String | Write-Host

Step '2) copy v10 tools (backup old pipeline.py / eval_image_level.py once)'
if (-not (Test-Path .\pipeline_before_v10.py)) { Copy-Item .\pipeline.py .\pipeline_before_v10.py }
if ((Test-Path .\eval_image_level.py) -and -not (Test-Path .\eval_image_level_before_v10.py)) { Copy-Item .\eval_image_level.py .\eval_image_level_before_v10.py }
foreach ($f in 'make_v10.py','style_aug.py','pipeline.py','pipeline_v10.env','pipeline_v10a_data.env','pipeline_v10b.env','eval_image_level.py','polyp_recall_by_size.py') {
    if (-not (Test-Path "$Tools\$f")) { Fail "$Tools\$f missing" }
    Copy-Item "$Tools\$f" . -Force
}
if (-not (Test-Path .\pipeline_v9b_mosaic.env)) { Write-Host '[note] pipeline_v9b_mosaic.env not here; step 6 will skip v9b' }

Step '3) find PolypGen single frames (data_C1 ... data_C6)'
$PG = $null
foreach ($c in "$Root\labelled_images\PolypGen_selected", "$Root\external\PolypGen_selected", "$Root\labelled_images\PolypGen2021_MultiCenterData_v3",
               "$Root\external\PolypGen2021_MultiCenterData_v3", "$Root\external\PolypGen", 'G:\kvasir-capsule-labeled-images\labelled_images\PolypGen_selected',
               'F:\kvasir-capsule-labeled-images\labelled_images\PolypGen_selected', 'E:\kvasir-capsule-labeled-images\labelled_images\PolypGen_selected') {
    if (-not (Test-Path -LiteralPath $c)) { continue }   # drive / folder missing (G: not plugged in, etc.)
    if ((Test-Path "$c\data_C1") -or (Get-ChildItem -LiteralPath $c -Directory -ErrorAction SilentlyContinue | Where-Object { Test-Path "$($_.FullName)\data_C1" })) { $PG = $c; break }
}
if ($PG) { Write-Host "PolypGen single frames: $PG"; $PGArg = @('--polypgen-sf', $PG) } else { Fail "PolypGen data_C1..C6 not found. Copy PolypGen_selected to $Root\labelled_images\PolypGen_selected first" }

Step '4) make_v10 dry-run + build + verify'
if (Test-Path "$V10\manifest.csv") {
    Write-Host "$V10 already exists, skip build"
} else {
    if (Test-Path $V10) { Fail "$V10 exists but has no manifest.csv (half-built?). Delete or rename it, then rerun" }
    & $Py make_v10.py --src $V8 @PGArg --polypsset $PSet --out $V10 --dry-run 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { Fail 'make_v10 dry-run failed' }
    & $Py make_v10.py --src $V8 @PGArg --polypsset $PSet --out $V10 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { Fail 'make_v10 build failed' }
}
& $Py merge_seeai.py verify --dataset $V10 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { Fail 'verify failed' }

Step '5) pipeline v10b: FP32 -> QAT -> fold -> export -> eval'
# not piped: run_pipeline.ps1 uses ErrorActionPreference Stop; each stage is logged in runs\merged_v10_polypdata_styleaug_800\logs
.\run_pipeline.ps1 -EnvFile .\pipeline_v10b.env
if ($LASTEXITCODE -ne 0) { Fail 'pipeline v10 failed (see runs\merged_v10b_pgsf_nogain_800\logs). Rerunning this script continues from the failed stage' }

Step '6) image-level compare v9b / v10 / v10b on the v10 dataset + polyp recall by size'
$envs = @('--env', '.\pipeline_v10.env', '--env', '.\pipeline_v10b.env')
$runs = @('--run', 'v10=runs\merged_v10_polypdata_styleaug_800', '--run', 'v10b=runs\merged_v10b_pgsf_nogain_800')
if (Test-Path .\pipeline_v9b_mosaic.env) {
    $envs = @('--env', '.\pipeline_v9b_mosaic.env') + $envs
    $runs = @('--run', 'v9b=runs\merged_v9b_v8fp32_qatlr1e6_mosaic') + $runs
}
& $Py eval_image_level.py @envs --dataset $V10 --out runs\compare_v9b_v10_v10b 2>&1 | ForEach-Object { "$_" }
& $Py polyp_recall_by_size.py --dataset $V10 @runs --out runs\compare_v9b_v10_v10b\polyp_recall_by_size.md 2>&1 | ForEach-Object { "$_" }

Step 'ALL DONE'
Stop-Transcript | Out-Null
