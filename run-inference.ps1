param(
    [int]$Samples = 1,
    [int]$Steps = 32,
    [int]$Seed = 42,
    [ValidateSet('none','w8','w8a8')][string]$Quantization = 'none',
    [string]$QuantizedCheckpoint,
    [string]$ExportQuantized,
    [string]$OutputDirectory,
    [ValidateSet('dequant','native')][string]$QuantBackend,
    [string]$TensorRTEngine
)
$ErrorActionPreference = 'Stop'
$pythonExe = Join-Path $PSScriptRoot '.venv-inference\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw 'Project environment missing. Create .venv-inference and install the inference requirements first.'
}
$env:HF_HOME = Join-Path $PSScriptRoot '.cache\huggingface'
$env:PYTHONUTF8 = '1'
$extraArgs = @('--quantization', $Quantization)
if ($QuantBackend) { $extraArgs += @('--quant-backend', $QuantBackend) }
if ($TensorRTEngine) { $extraArgs += @('--tensorrt-engine', $TensorRTEngine) }
if ($QuantizedCheckpoint) { $extraArgs += @('--quantized-checkpoint', $QuantizedCheckpoint) }
if ($ExportQuantized) { $extraArgs += @('--export-quantized', $ExportQuantized) }
if ($OutputDirectory) { $extraArgs += @('--output', $OutputDirectory) }
& $pythonExe (Join-Path $PSScriptRoot 'ELF\scripts\infer_smoke.py') --samples $Samples --steps $Steps --seed $Seed @extraArgs
if ($LASTEXITCODE -ne 0) { throw "ELF inference failed with exit code $LASTEXITCODE" }
