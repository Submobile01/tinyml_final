param(
    [ValidateRange(1,100000)][int]$Samples = 1000,
    [ValidateSet(32,64)][int]$Steps = 32,
    [int]$Seed = 42,
    [ValidateRange(1,64)][int]$BatchSize = 4
)
$ErrorActionPreference = 'Stop'
$pythonExe = Join-Path $PSScriptRoot '.venv-inference\Scripts\python.exe'
$env:HF_HOME = Join-Path $PSScriptRoot '.cache\huggingface'
$env:PYTHONUTF8 = '1'
$runName = 'elf_b_owt_{0}steps_seed{1}_{2}' -f $Steps,$Seed,(Get-Date -Format 'yyyyMMdd_HHmmss_fff')
$outputDir = Join-Path $PSScriptRoot "ELF\outputs\$runName"
& $pythonExe (Join-Path $PSScriptRoot 'ELF\scripts\infer_smoke.py') --samples $Samples --steps $Steps --seed $Seed --batch-size $BatchSize --quiet --reference-seed --output $outputDir
if ($LASTEXITCODE -ne 0) { throw "Generation failed with exit code $LASTEXITCODE" }
& (Join-Path $PSScriptRoot 'run-evaluation.ps1') -InputFile (Join-Path $outputDir 'samples.jsonl') -BatchSize 1
Write-Host "Run saved to $outputDir"
