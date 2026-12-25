# LSNet 轻量单图超分实验汇总（100k，三次种子）

> 数据集：DIV2K 前 400 张训练、100 张验证；测试集 Set5 / Set14 / BSD100 / Urban100（共 219 张）。
> 评价：Y 通道，×4，bicubic 退化，裁边 4 像素；训练 100k iter，batch 16，LR patch 64，Adam 2e-4 cosine，L1。
> 硬件：RTX 4050 Laptop 6GB；正式结果为 seed 0 / 1 / 2 三个随机种子的均值±样本标准差（n−1）。

## 1. 主结果（三次种子均值±标准差）

| 模型 | 参数量 | MACs@64² | Set5 PSNR | Set14 PSNR | BSD100 PSNR | Urban100 PSNR | 平均 PSNR | 平均 SSIM | GPU 延迟* | CPU 延迟* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | — | — | 26.3401 | 23.6251 | 23.2797 | 20.5053 | 22.1048 | 0.6573 | — | — |
| LSNet-B | 282,224 | 1,153.7 M | 27.7395±0.0131 | 24.9406±0.0047 | 24.3919±0.0048 | 22.4949±0.0104 | 23.6372±0.0060 | 0.7139±0.0001 | 1.001 ms | 6.806 ms |
| LSNet-D | 260,120 | 1,048.3 M | 27.7998±0.0161 | 24.9774±0.0109 | 24.3804±0.0023 | 22.4860±0.0121 | 23.6316±0.0056 | 0.7138±0.0002 | 3.927 ms | 10.183 ms |
| LSNet-H | 304,368 | 1,238.6 M | 27.7201±0.0371 | 24.8913±0.0079 | 24.3463±0.0039 | 22.2563±0.0051 | 23.5038±0.0005 | 0.7089±0.0002 | 5.151 ms | 19.802 ms |
| LSNet-H-fused | 287,728 | 1,171.5 M | 同 H | 同 H | 同 H | 同 H | 23.5038±0.0005 | 0.7089±0.0002 | 4.508 ms | 17.443 ms |

\* 单张 64×64 Y 输入、batch=1，RTX 4050 Laptop 6GB；CPU 为同机 5 次平均。GPU 延迟含固定调度开销，仅作相对参考。

各次种子的最终平均 PSNR / SSIM：

| 模型 | seed 0 | seed 1 | seed 2 | 均值±标准差 |
|---|---|---|---|---|
| LSNet-B | 23.6346 / 0.7140 | 23.6440 / 0.7140 | 23.6330 / 0.7138 | 23.6372±0.0060 / 0.7139±0.0001 |
| LSNet-D | 23.6379 / 0.7138 | 23.6272 / 0.7140 | 23.6297 / 0.7136 | 23.6316±0.0056 / 0.7138±0.0002 |
| LSNet-H | 23.5036 / 0.7086 | 23.5035 / 0.7090 | 23.5044 / 0.7089 | 23.5038±0.0005 / 0.7089±0.0002 |

## 2. 结论

- **B 与 D 基本持平**：D 少 7.8% 参数、9.1% MACs；D−B 的平均 PSNR 差为 **−0.0056±0.0103 dB**，逐种子差值为 +0.0034 / −0.0168 / −0.0034 dB，方向不一致，不能判定 D 在精度上更优。D 的质量-资源折中最好。
- **D 的实际延迟不低**：PDB 的多次 split/concat 与 SE 形成串行小算子，GPU 延迟约为 B 的 3.9 倍；理论 MACs 省不等于实际延迟低。
- **H 在 400 张/100k 下未体现容量优势**：三次种子平均 PSNR 比 B 低 **0.1334±0.0063 dB**，且三次种子均为负；参数量、MACs、延迟都更高。多分支 + 重参数化虽可融合，但小数据下训练更难，收益不足；这是负结果。
- **H 融合有效**：融合后参数 304,368→287,728（−5.5%），GPU 延迟 5.151→4.508 ms（−12.5%）；在 seed 0 权重上四个测试集 PSNR/SSIM 不变，单图像素 max|diff|=1.54e-4（float32 累积误差）。
- 相对 bicubic，B/D/H 的平均 PSNR 分别提升约 **+1.53 / +1.53 / +1.40 dB**。
- 种子间平均 PSNR 标准差：B 0.0060、D 0.0056、H 0.0005 dB；D−B 的差异小于种子波动。

## 3. 训练曲线

曲线见 `report/figures/fig_training_curves.png`（5k–100k，三次种子的平均验证 PSNR）。

- B：85k 23.6329 → 100k 23.6372（+0.0043）；
- D：85k 23.6303 → 100k 23.6316（+0.0013）；
- H：85k 23.4980 → 100k 23.5038（+0.0058），始终低于 B/D；
- 5k 时 B/D/H 分别为 23.2384 / 23.1634 / 23.0147，均已超过 Bicubic 22.1048；B/D 在 85k 后基本走平，所有曲线均未发散。

## 4. 复现命令

```powershell
.venv\Scripts\python.exe tools\make_train_patches.py
.venv\Scripts\python.exe train.py --model B --iters 100000 --val-every 5000 --save-every 10000 --num-workers 0 --out-dir runs100k\LSNet-B
.venv\Scripts\python.exe train.py --model D --iters 100000 --val-every 5000 --save-every 10000 --num-workers 0 --out-dir runs100k\LSNet-D
.venv\Scripts\python.exe train.py --model H --iters 100000 --val-every 5000 --save-every 10000 --num-workers 0 --out-dir runs100k\LSNet-H
powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_seed.ps1 -Seed 1
powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_seed.ps1 -Seed 2
.venv\Scripts\python.exe tools\collect_seed_repeats.py
.venv\Scripts\python.exe tools\benchmark_latency.py --runs runs100k --out runs100k\latency.json
.venv\Scripts\python.exe tools\compare_runs.py --runs runs100k --out runs100k\comparison.md
```

## 5. 局限

- 只用 DIV2K 前 400 张、Y 通道与 bicubic 退化；已做 3 个随机种子，但种子数仍有限，结论应限定在“本数据、本预算”下。
- 未完成全部消融（D 去 SE / 等分切分，H 去 Branch C/跨块聚合）。
- 未训练真实退化、噪声、压缩与盲超分；感知指标（LPIPS）未展开。
- H 的重参数化只验证推理等价性，未做“融合后继续微调”的版本。
