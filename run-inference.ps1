param(
    [int]$Samples = 1,
    [int]$Steps = 32,
    [int]$Seed = 42
)
$ErrorActionPreference = 'Stop'
$pythonExe = Join-Path $PSScriptRoot '.venv-inference\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw 'Project environment missing. Create .venv-inference and install the inference requirements first.'
}
$env:HF_HOME = Join-Path $PSScriptRoot '.cache\huggingface'
$env:PYTHONUTF8 = '1'
& $pythonExe (Join-Path $PSScriptRoot 'ELF\scripts\infer_smoke.py') --samples $Samples --steps $Steps --seed $Seed
if ($LASTEXITCODE -ne 0) { throw "ELF inference failed with exit code $LASTEXITCODE" }
