param(
    [Parameter(Mandatory = $true)]
    [int]$Seed
)

$ErrorActionPreference = "Stop"
$root = "D:\intelligence_system\ClassDesign"
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$base = Join-Path $root "runs100k\seeds\seed$Seed"
New-Item -ItemType Directory -Force -Path $base | Out-Null
$driver = Join-Path $base "_driver.log"

"=== seed $Seed run started $(Get-Date -Format o) ===" | Out-File -Encoding utf8 -Append $driver
foreach ($m in @("B", "D", "H")) {
    $out = Join-Path $base "LSNet-$m"
    $log = Join-Path $base "LSNet-$m.log"
    if (Test-Path (Join-Path $out "metrics.jsonl")) {
        $last = Get-Content (Join-Path $out "metrics.jsonl") -Tail 1 -Encoding UTF8 | ConvertFrom-Json
        if ([int]$last.step -eq 100000) {
            "=== skip LSNet-$m (already 100k) $(Get-Date -Format o) ===" | Out-File -Encoding utf8 -Append $driver
            continue
        }
        "=== partial LSNet-$m exists; remove and restart $(Get-Date -Format o) ===" | Out-File -Encoding utf8 -Append $driver
        Remove-Item $out -Recurse -Force
    } elseif (Test-Path $out) {
        "=== partial LSNet-$m exists; remove and restart $(Get-Date -Format o) ===" | Out-File -Encoding utf8 -Append $driver
        Remove-Item $out -Recurse -Force
    }
    "=== start LSNet-$m seed=$Seed $(Get-Date -Format o) ===" | Out-File -Encoding utf8 -Append $driver
    $cmd = "`"$py`" train.py --model $m --iters 100000 --seed $Seed --out-dir `"$out`" --train-dir `"$root\datasets\DIV2K\train_HR`" --benchmark-dir `"$root\datasets\benchmark`" --patch-cache `"$root\datasets\DIV2K_train_patches`" --scale 4 --patch-size 64 --batch-size 16 --subset 400 --num-workers 0 --val-every 5000 --save-every 10000 --log-every 100 > `"$log`" 2>&1"
    cmd /c $cmd
    if ($LASTEXITCODE -ne 0) {
        "=== FAILED LSNet-$m seed=$Seed exit=$LASTEXITCODE $(Get-Date -Format o) ===" | Out-File -Encoding utf8 -Append $driver
        exit $LASTEXITCODE
    }
    "=== done LSNet-$m seed=$Seed $(Get-Date -Format o) ===" | Out-File -Encoding utf8 -Append $driver
}
"=== all LSNet-B/D/H done for seed $Seed $(Get-Date -Format o) ===" | Out-File -Encoding utf8 -Append $driver
