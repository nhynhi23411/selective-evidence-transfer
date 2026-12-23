# Run one budget-sized batch of the 80-drug grid on a chosen Modal account,
# then pull its results to local disk so batches from different accounts can
# be combined. Each batch is ~8 jobs, ~16 A10G-hours, about $18.
#
#   .\run_80drug_batch.ps1 -Profile account-moi -Batch 1
#
param(
    [Parameter(Mandatory=$true)][string]$Profile,
    [Parameter(Mandatory=$true)][ValidateSet('1','2','3','4','5')][string]$Batch
)

$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'

Write-Host "=== switching to profile $Profile ===" -ForegroundColor Cyan
python -m modal profile activate $Profile
if (-not $?) { throw "could not activate profile $Profile" }

Write-Host "=== running batch $Batch ===" -ForegroundColor Cyan
python -m modal run modal_app.py --target "cv_repeats_80drug_batch$Batch"
if (-not $?) { throw "batch $Batch failed on $Profile" }

Write-Host "=== pulling results to local disk ===" -ForegroundColor Cyan
$dest = "checkpoints\pretrained_pair_cv_repeats_80drug"
New-Item -ItemType Directory -Force $dest | Out-Null
python -m modal volume get b2bnet-cv-results cv_repeats_80drug $dest --force

Write-Host "=== done: batch $Batch on $Profile ===" -ForegroundColor Green
Get-ChildItem -Recurse $dest -Filter 'fold_*.results.json' |
    Group-Object { $_.Directory.Name } |
    ForEach-Object { "  {0}: {1} folds" -f $_.Name, $_.Count }
