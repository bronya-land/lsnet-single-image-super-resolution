$ErrorActionPreference = "Stop"
$root = "D:\intelligence_system\ClassDesign"
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$base = Join-Path $root "runs100k"
New-Item -ItemType Directory -Force -Path $base | Out-Null
$driver = Join-Path $base "_driver.log"

"=== 100k run started $(Get-Date -Format o) ===" | Out-File -Encoding utf8 -Append $driver
foreach ($m in @("B", "D", "H")) {
    $out = Join-Path $base "LSNet-$m"
    $log = Join-Path $base "LSNet-$m.log"
    "=== start LSNet-$m $(Get-Date -Format o) ===" | Out-File -Encoding utf8 -Append $driver
    $cmd = "`"$py`" train.py --model $m --iters 100000 --out-dir `"$out`" --train-dir `"$root\datasets\DIV2K\train_HR`" --benchmark-dir `"$root\datasets\benchmark`" --patch-cache `"$root\datasets\DIV2K_train_patches`" --scale 4 --patch-size 64 --batch-size 16 --subset 400 --num-workers 0 --seed 0 --val-every 5000 --save-every 10000 --log-every 100 > `"$log`" 2>&1"
    cmd /c $cmd
    if ($LASTEXITCODE -ne 0) {
        "=== FAILED LSNet-$m exit=$LASTEXITCODE $(Get-Date -Format o) ===" | Out-File -Encoding utf8 -Append $driver
        exit $LASTEXITCODE
    }
    "=== done LSNet-$m $(Get-Date -Format o) ===" | Out-File -Encoding utf8 -Append $driver
}
"=== all 100k runs done $(Get-Date -Format o) ===" | Out-File -Encoding utf8 -Append $driver
