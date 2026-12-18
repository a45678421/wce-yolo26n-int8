# v11o2o -> FPGA with the one2one (NMS-free) head only. CPU only (does not need the GPU), ~10-20 min.
#   1) verify_int8.py --head one2one : graph = backbone + neck + one2one head (one2many convs removed), W8A8 proofs,
#      own INT8 ONNX (no TopK / NMS inside), FP32 vs INT8 size/speed  -> results\int8_verify_o2o\report.md
#   2) export_fpga.py on that ONNX : int8 weights (.mem/.bin), layers.json, graph.json, golden data
#      -> results\int8_verify_o2o\fpga_export\summary.md
# Usage: powershell -ExecutionPolicy Bypass -File <this folder>\run_v11o2o_fpga.ps1   [-Image <one image path>] [-Mem]
param([string]$Image = '', [switch]$Mem)

$Tools = $PSScriptRoot
$P   = 'D:\kvasir-capsule-labeled-images\labelled_images\quantization\brevitas_int8_kvasir\yolo26n_merged_pipeline'
$Log = 'D:\Downloads\v11\v11o2o_fpga_log.txt'
New-Item -ItemType Directory -Force (Split-Path $Log) | Out-Null
Start-Transcript -Path $Log -Append | Out-Null
function Step($m) { Write-Host "`n===== $(Get-Date -Format 'MM-dd HH:mm:ss')  $m =====" }
function Fail($m) { Write-Host "`n!!!!! STOP: $m"; Stop-Transcript | Out-Null; exit 1 }

Set-Location $P
$Py = if (Test-Path "$P\.venv_y26\Scripts\python.exe") { "$P\.venv_y26\Scripts\python.exe" } else { "$P\..\.venv\Scripts\python.exe" }
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Write-Host "python = $Py"
$Run = 'runs\merged_v11o2o_qat_800'
if (-not (Test-Path "$Run\int8_deploy\weights\best.pt")) { Fail "$P\$Run\int8_deploy\weights\best.pt not found" }
if (-not (Test-Path '.\pipeline_v11o2o.env')) { Fail "$P\pipeline_v11o2o.env not found" }

Step '0) copy files (old verify_int8.py kept as verify_int8_before_o2o.py)'
foreach ($f in 'o2o_qat.py', 'verify_int8.py', 'export_fpga.py') { if (-not (Test-Path "$Tools\$f")) { Fail "$Tools\$f missing" } }
if ((Resolve-Path $Tools).Path -ne (Resolve-Path $P).Path) {
    if ((Test-Path 'verify_int8.py') -and -not (Test-Path 'verify_int8_before_o2o.py')) { Copy-Item 'verify_int8.py' 'verify_int8_before_o2o.py' }
    foreach ($f in 'o2o_qat.py', 'verify_int8.py', 'export_fpga.py') { Copy-Item "$Tools\$f" . -Force }
}

Step '1) verify_int8.py --head one2one (CPU)'
$va = @('verify_int8.py', '--env', '.\pipeline_v11o2o.env', '--head', 'one2one')
if ($Image) { $va += @('--image', $Image) }
& $Py @va 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { Fail 'verify_int8.py failed' }

Step '2) export_fpga.py on the one2one-only INT8 ONNX'
$Onnx = "$Run\results\int8_verify_o2o\int8_weights_int8.onnx"
if (-not (Test-Path $Onnx)) { Fail "$Onnx not found" }
$ea = @('export_fpga.py', '--onnx', $Onnx)
if ($Image) { $ea += @('--image', $Image) }
if ($Mem) { $ea += '--mem' }
& $Py @ea 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { Fail 'export_fpga.py failed' }

Step "ALL DONE -> $P\$Run\results\int8_verify_o2o\report.md and ...\fpga_export\summary.md"
Stop-Transcript | Out-Null
