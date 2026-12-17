# v11o2o on the 5070: rerun ONLY QAT -> fold from v11's FP32 weights, aimed at the one2one (NMS-free) head,
# then compare with v11 (both heads). No FP32 training. Expected ~9-11 h (QAT ~6-7 h).
#   0) copy the v11o2o files into the pipeline folder (old pipeline.py kept as pipeline_before_v11o2o.py)
#   1) diagnostic on the EXISTING v11 INT8 model: which part of the one2one head breaks under INT8 (~15-25 min)
#   2) pipeline.py check -> data -> (reuse v11 FP32) -> qat -> fold -> export      [RUN_TAG merged_v11o2o_qat_800]
#   3) same diagnostic on the new model
#   4) image level (INT8, one2one and one2many) v11 vs v11o2o -> runs\compare_v11_v11o2o_o2o / _o2m
#   5) lesion level + polyp recall by size (one2one and one2many)
#   6) pipeline eval stage (box level, both heads)  -> runs\merged_v11o2o_qat_800\results\summary.md
# Usage:  powershell -ExecutionPolicy Bypass -File <folder with these files>\run_v11o2o.ps1
#         -SkipDiag  : skip steps 1 and 3          -EvalOnly : only steps 3-6 (after training finished)
#         -CheckOnly : copy files + quick diagnostic on 200 images + check/data stages, then stop (~5 min)
# Rerunning continues where it stopped (finished pipeline stages are skipped). Log: D:\Downloads\v11\v11o2o_log.txt
param([switch]$SkipDiag, [switch]$EvalOnly, [switch]$CheckOnly)

$Tools = $PSScriptRoot
$P   = 'D:\kvasir-capsule-labeled-images\labelled_images\quantization\brevitas_int8_kvasir\yolo26n_merged_pipeline'
$V11 = 'D:\kvasir-capsule-labeled-images\labelled_images\images\datasets\gi_bleeding_polyp_wce_seeai_v11rc_20261210'
$Log = 'D:\Downloads\v11\v11o2o_log.txt'
New-Item -ItemType Directory -Force (Split-Path $Log) | Out-Null
Start-Transcript -Path $Log -Append | Out-Null
function Step($m) { Write-Host "`n===== $(Get-Date -Format 'MM-dd HH:mm:ss')  $m =====" }
function Fail($m) { Write-Host "`n!!!!! STOP: $m"; Stop-Transcript | Out-Null; exit 1 }

Set-Location $P
$Py = if (Test-Path "$P\.venv_y26\Scripts\python.exe") { "$P\.venv_y26\Scripts\python.exe" } else { "$P\..\.venv\Scripts\python.exe" }
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Write-Host "python = $Py"
$V11Run = 'runs\merged_v11_realcolon_800'
$NewRun = 'runs\merged_v11o2o_qat_800'
if (-not (Test-Path "$V11Run\fp32_relu\weights\best.pt")) { Fail "$P\$V11Run\fp32_relu\weights\best.pt not found" }
if (-not (Test-Path "$V11Run\int8_deploy\weights\best.pt")) { Fail "$P\$V11Run\int8_deploy\weights\best.pt not found" }

Step '0) copy v11o2o files into the pipeline folder'
$Files = 'pipeline.py','o2o_qat.py','diag_o2o_quant.py','pipeline_v11o2o.env','eval_lesion_level.py','polyp_recall_by_size.py'
foreach ($f in $Files) { if (-not (Test-Path "$Tools\$f")) { Fail "$Tools\$f missing" } }
if ((Resolve-Path $Tools).Path -ne (Resolve-Path $P).Path) {
    # pipeline.py that v11 ran with (= v10_tools version); anything else is kept but reported
    $Known = '749a71217c6b45f44f2dc4ae6fd2e67102b42ce6b0a053fed90072227057ea48'
    if (-not (Test-Path 'pipeline_before_v11o2o.py')) {
        Copy-Item 'pipeline.py' 'pipeline_before_v11o2o.py'
        $h = (Get-FileHash 'pipeline.py' -Algorithm SHA256).Hash.ToLower()
        if ($h -ne $Known) { Write-Host "[note] the old pipeline.py is not the version Claude edited (sha256 $h); it is saved as pipeline_before_v11o2o.py" }
    }
    foreach ($f in $Files) { Copy-Item "$Tools\$f" . -Force }
}
& $Py -c "import o2o_qat, pipeline; print('import OK')" 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { Fail 'python cannot import pipeline.py / o2o_qat.py' }

if ($CheckOnly) {
    Step 'CHECK: quick diagnostic on 200 val images of v11 + check/data stages'
    & $Py diag_o2o_quant.py --env .\pipeline_v11.env --max-images 200 --quick --out "$V11Run\results\diag_o2o_check" 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { Fail 'diag_o2o_quant.py failed' }
    & $Py pipeline.py all --env .\pipeline_v11o2o.env --to fp32_relu 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { Fail 'pipeline check/data failed' }
    Step "CHECK OK -> $P\$V11Run\results\diag_o2o_check\diag_o2o.md . Now run again without -CheckOnly."
    Stop-Transcript | Out-Null; exit 0
}

if (-not $EvalOnly) {
    if (-not $SkipDiag) {
        Step '1) one2one quantization diagnostic on the existing v11 INT8 model (val, 3000 images)'
        & $Py diag_o2o_quant.py --env .\pipeline_v11.env 2>&1 | ForEach-Object { "$_" }
        if ($LASTEXITCODE -ne 0) { Write-Host '[warn] diagnostic failed; continuing with training' }
    }
    Step '2) pipeline v11o2o: check, data, reuse v11 FP32, QAT (one2one), fold, export'
    & $Py pipeline.py all --env .\pipeline_v11o2o.env --to export 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { Fail "pipeline failed; see $P\$NewRun\logs. Rerun the same command to continue." }
}
if (-not (Test-Path "$NewRun\int8_deploy\weights\best.pt")) { Fail "$NewRun\int8_deploy\weights\best.pt not found (training not finished)" }

if (-not $SkipDiag) {
    Step '3) same diagnostic on the new v11o2o INT8 model'
    & $Py diag_o2o_quant.py --env .\pipeline_v11o2o.env 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { Write-Host '[warn] diagnostic failed; continuing' }
}

Step '4) image level v11 vs v11o2o (INT8; one2one, then one2many)'
$envs = @('--env', '.\pipeline_v11.env', '--env', '.\pipeline_v11o2o.env')
& $Py eval_image_level.py @envs --models int8_deploy_folded --batch 8 --head one2one --out 'runs\compare_v11_v11o2o_o2o' 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { Fail 'eval_image_level (one2one) failed' }
& $Py eval_image_level.py @envs --models int8_deploy_folded --batch 8 --out 'runs\compare_v11_v11o2o_o2m' 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { Fail 'eval_image_level (one2many) failed' }

Step '5) lesion level + polyp recall by size'
$runs = @('--run', "v11=$V11Run", '--run', "v11o2o=$NewRun")
foreach ($sd in 'image_level_o2o', 'image_level') {
    $o = if ($sd -eq 'image_level_o2o') { 'runs\compare_v11_v11o2o_o2o' } else { 'runs\compare_v11_v11o2o_o2m' }
    & $Py eval_lesion_level.py --dataset $V11 @runs --model int8_deploy_folded --subdir $sd --out "$o\lesion_level.md" 2>&1 | ForEach-Object { "$_" }
    & $Py polyp_recall_by_size.py --dataset $V11 @runs --model int8_deploy_folded --subdir $sd --out "$o\polyp_recall_by_size.md" 2>&1 | ForEach-Object { "$_" }
}

Step '6) pipeline eval stage (box level, one2many + one2one)'
& $Py pipeline.py eval --env .\pipeline_v11o2o.env 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { Write-Host '[warn] box-level eval failed (image-level results above are complete)' }

Step "ALL DONE -> $P\runs\compare_v11_v11o2o_o2o (main), compare_v11_v11o2o_o2m, $NewRun\results\diag_o2o, $NewRun\fold.done.json"
Stop-Transcript | Out-Null
