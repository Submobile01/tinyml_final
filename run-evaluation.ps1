param(
    [string]$InputFile = 'ELF\outputs\inference_smoke\samples.jsonl',
    [int]$BatchSize = 1
)
$ErrorActionPreference = 'Stop'
$pythonExe = Join-Path $PSScriptRoot '.venv-inference\Scripts\python.exe'
$modelPath = Join-Path $PSScriptRoot '.cache\models\gpt2-large'
if (-not [System.IO.Path]::IsPathRooted($InputFile)) { $InputFile = Join-Path $PSScriptRoot $InputFile }
if (-not (Test-Path -LiteralPath $InputFile)) { throw "Missing samples: $InputFile" }
if (-not (Test-Path -LiteralPath (Join-Path $modelPath 'download_manifest.json'))) {
    throw 'Download the evaluator first: .\.venv-inference\Scripts\python.exe ELF/scripts/download_evaluator.py'
}
$env:HF_HOME = Join-Path $PSScriptRoot '.cache\huggingface'
$env:PYTHONUTF8 = '1'
& $pythonExe (Join-Path $PSScriptRoot 'ELF\scripts\eval_ppl.py') --input $InputFile --model $modelPath --batch_size $BatchSize --max_length 1024
if ($LASTEXITCODE -ne 0) { throw "Evaluation failed with exit code $LASTEXITCODE" }
