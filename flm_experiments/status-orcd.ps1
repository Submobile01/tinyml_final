param([switch]$Collect)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$keyPath = Join-Path $projectRoot '.cache/orcd/flm_ed25519'
$jobFile = Join-Path $projectRoot 'results/flm/orcd/jobs.json'
$record = Get-Content -Raw -LiteralPath $jobFile | ConvertFrom-Json
$jobIds = ($record.jobs.PSObject.Properties.Value -join ',')
# ORCD's PAM handshake needs keyboard-interactive even after successful web login;
# BatchMode=yes would reject it. Authenticate at https://orcd-ood.mit.edu first.
& ssh -i $keyPath -o IdentitiesOnly=yes 'rogeryj@orcd-login' "squeue -u rogeryj -o '%.18i %.20j %.8T %.10M %R'; sacct -j $jobIds --format=JobID,State,Elapsed,ExitCode"
if ($LASTEXITCODE -ne 0) { throw 'ORCD status check failed. Renew the OnDemand web login if needed.' }
if ($Collect) {
    $destination = Join-Path $projectRoot 'results/flm/orcd/collected'
    New-Item -ItemType Directory -Force -Path $destination | Out-Null
    & scp -r -i $keyPath -o IdentitiesOnly=yes 'rogeryj@orcd-login:flm-quantization-20261118/results/flm' $destination
    if ($LASTEXITCODE -ne 0) { throw 'ORCD result collection failed.' }
}
