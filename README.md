# LSNet：轻量单图超分课程设计

本仓库实现三个受控对比的轻量超分网络（LSNet-B / LSNet-D / LSNet-H），
配套 DIV2K 与常用基准数据集下载脚本、结构单测和后续训练/评测入口。

> **GitHub 发布副本说明**
>
> 这是课程设计的可运行整理版，已保留最终模型权重、训练指标、定性结果、源码、图表与课程报告。为控制体积和保护隐私，**不包含** `.venv`、本地 `data/`（账号数据库与应用输出）、大体积 DIV2K／基准集／训练 patch 原图、论文 PDF 及报告排版过程中的草稿和模板。数据集可按 [`datasets/README.md`](datasets/README.md) 用脚本重新下载；应用首次启动会自动创建本地 `data/`。发布副本中的课程设计报告封面姓名、学号、班级与文档模板作者元数据已隐去，原始文件未被改动。

## 当前进度

- [x] 结构设计文档：`design/网络结构修改方案.md`
- [x] 三个模型代码：`models/`
- [x] 基准数据集：Set5 / Set14 / BSD100 / Urban100（HR）
- [x] DIV2K train/valid：800 + 100 张
- [x] 全部 1,119 张 PNG 已完成计数/尺寸/重复哈希校验
- [x] 训练：B/D/H 各 3 个随机种子、每个 100k iter（共 900k 步），结果见 `results/results_summary.md`
- [x] 对比/延迟/融合实验与定性图
- [x] Web UI 与 SQLite 历史记录：`app.py`
- [x] 课程设计报告 docx：`课程设计报告.docx`（5 章、模型结构修改与对比实验合并到第3章、系统内容精简到第4章；含三次种子结果与系统开发成本估算）
- [x] 报告排版、图表、100k 数据同步（含 B/D/H 三张网络结构图）

## 环境

- Windows 10/11，Python 3.9.10
- 建议使用虚拟环境：

```bat
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

PyTorch 的 CPU/CUDA 安装方式见 `requirements.txt` 顶部注释。当前代码只依赖
PyTorch、NumPy、Pillow 等常规包，不依赖第三方 SR 框架。

## 模型

| 名称 | 特征块 | 参数量 | MACs @64² | 说明 |
|---|---|---:|---:|---|
| LSNet-B | 3 × RB | 282,224 | 1,153.7 M | 残差 + PixelShuffle 基线 |
| LSNet-D | 3 × PDB | 260,120 | 1,048.3 M | 逐级半蒸馏 + SE |
| LSNet-H | 4 × HRFB | 304,368 | 1,238.6 M | 蒸馏/重参数化/大核三分支 + 跨块聚合 |

LSNet-H 推理前可调用 `model.fuse()`，把每个 HRFB 的 Branch B（3×3 + 1×1 +
identity）精确融合为单个 3×3，参数量降为 287,728，MACs 约 1,171.5 M。

```python
from models import build_model, count_parameters

model = build_model("LSNet-B", scale=4)
print(count_parameters(model))   # 282224

model_h = build_model("LSNet-H", scale=4)
model_h.fuse()                   # 仅推理时调用
```

输入为单通道 Y 图，数值范围 `[0, 1]`；输出为 `scale` 倍图，已在模型内加双三次
底图（全局残差）。

## 测试

```bat
pytest -q tests/test_models.py
```

单测覆盖：输出尺寸（×2/×3/×4）、参数量、无 BatchNorm、H 融合数值一致性。

## 小迭代冒烟

只跑 2 个优化步，用于确认显存/前后向，不保存权重：

```bat
.\.venv\Scripts\python.exe tools\smoke_train.py --patch 256 --batches 4 8 12 16
```

RTX 4050 Laptop 6GB 上，batch=16、HR 256 / LR 64 的峰值显存约 0.6GB，
B/D/H 单步约 54/62/72 ms。

## 训练

Windows 沙箱下 DataLoader 多进程会因命名管道被拒绝而失败，因此固定
`--num-workers 0`；直接解码 2K PNG 约 2.2 s/step，所以先用脚本缓存 patch：

```bat
.\.venv\Scripts\python.exe tools\make_train_patches.py --patches-per-image 16
```

缓存为 400 张 DIV2K 图 × 16 个 256×256 HR patch（LR 64×64，uint8），
共 6400 对。然后：

```bat
.\.venv\Scripts\python.exe train.py --model B --iters 100000 --num-workers 0 --out-dir runs100k/LSNet-B
.\.venv\Scripts\python.exe train.py --model D --iters 100000 --num-workers 0 --out-dir runs100k/LSNet-D
.\.venv\Scripts\python.exe train.py --model H --iters 100000 --num-workers 0 --out-dir runs100k/LSNet-H
```

100k iter 已完成；`runs100k/LSNet-X/` 下有
`last.pth`、`best.pth`、`metrics.jsonl` 和逐 step 日志。评估仅用权重：

```bat
.\.venv\Scripts\python.exe train.py --model B --eval-only --checkpoint runs100k/LSNet-B/best.pth --out-dir runs100k/LSNet-B-eval
```

## 实验结果

100k iter、DIV2K 前 400 张、Y 通道 ×4 的主结果（219 张测试图平均；正式结果为 seed 0/1/2 三个随机种子的均值±样本标准差）：

| 模型 | 参数量 | MACs@64² | 平均 PSNR | 平均 SSIM | GPU 延迟 |
|---|---:|---:|---:|---:|---:|
| Bicubic | — | — | 22.1048 | 0.6573 | — |
| LSNet-B | 282,224 | 1,153.7 M | 23.6372±0.0060 | 0.7139±0.0001 | 1.00 ms |
| LSNet-D | 260,120 | 1,048.3 M | 23.6316±0.0056 | 0.7138±0.0002 | 3.93 ms |
| LSNet-H | 304,368 | 1,238.6 M | 23.5038±0.0005 | 0.7089±0.0002 | 5.15 ms |

D−B 的平均 PSNR 差为 −0.0056±0.0103 dB，两者基本持平；D 少 7.8% 参数、9.1% MACs，资源效率更高。H 比 B 低 0.1334±0.0063 dB。种子重复实验的逐数据集、逐种子与资源对照见 `runs100k/seeds/seed_repeat_summary.md`；完整结果、训练曲线、融合实验与结论见 `results/results_summary.md`，定性对比见 `results/qualitative_Set5_0001.png`。

额外两个种子的启动方式（已有 100k 结果的模型会自动跳过）：

```bat
powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_seed.ps1 -Seed 1
powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_seed.ps1 -Seed 2
.\.venv\Scripts\python.exe tools\collect_seed_repeats.py
```

## Web UI

```bat
.\.venv\Scripts\python.exe app.py --port 8000
```

浏览器打开 <http://127.0.0.1:8000/>。系统面向“低分辨率输入 → ×4 高分辨率输出”：
选择/拖入 LR 图后先显示原图预览，点击“开始超分”后才请求模型并显示 HR；
页面展示 LR/HR 双栏、输入/输出尺寸与推理延迟，可下载 HR；
不在线做 B/D/H 或 Bicubic 对比，模型对比与 PSNR/SSIM 见课程报告和 `results/`。

**个人中心与账号**：首次使用点击“登录 / 注册”创建账号（用户名 3–24 位，密码至少 6 位），
注册后自动登录；未登录时仍可上传并预览原图，但点击“开始超分”会提示登录。登录后每次
超分结果写入个人历史，可在“个人中心”查看、下载 HR 或清空本人历史；不同账号的历史和
输出文件相互隔离。密码使用 PBKDF2-HMAC-SHA256（200,000 次迭代、随机盐）存储，会话令牌
仅通过 HttpOnly Cookie 传递，数据库只保存令牌的 SHA-256 摘要。接口包括
`GET /api/me`、`GET /api/history`、`POST /api/register`、`POST /api/login`、
`POST /api/logout`、`POST /api/clear` 以及需要登录的 `POST /api/sr`、`GET /api/sample`、
`GET /outputs/<name>`；`/api/sample-image` 保持公开，用于未登录时预览示例。

SQLite 数据库 `data/app.db` 包含 `users`、`sessions`、`history` 三张表，`history.user_id`
关联账号；旧版本数据库启动时自动加列并创建账号/会话表。截图见 `results/ui_home.png`
（主界面）、`results/ui_account_login.png`（登录注册）与 `results/ui_account_center.png`
（个人中心历史）。

## 手动测试图

`test_images/` 下有 12 组人工 bicubic ×4 降分辨率的 LR/HR 对照图：

- 输入：`test_images/LR/*.png`，边长 57–256，直接上传到系统。
- 参考：`test_images/HR/*.png`，同名 HR，尺寸恰好为 LR 的 4 倍。
- 预览：`test_images/preview_LR.png`；清单与生成方式见 `test_images/README.md`。

## 数据集

```bat
python datasets/download_datasets.py --all --workers 8
python datasets/download_datasets.py --verify-only
```

布局：

```text
datasets/
  DIV2K/
    train_HR/0001.png ... 0800.png
    valid_HR/0801.png ... 0900.png
  benchmark/
    Set5/HR/0001.png ... 0005.png
    Set14/HR/0001.png ... 0014.png
    BSD100/HR/0001.png ... 0100.png
    Urban100/HR/0001.png ... 0100.png
  samples/
    lr_0001.png              # UI 低清示例（128×128）
```

来源：DIV2K 官方站点；基准集取自 SelfExSR 仓库的 SRF_4 HR 图。详见
`datasets/README.md` 与 `datasets/manifest.json`。发布副本只带下载脚本、清单与少量界面示例图；完整训练集、基准集、训练 patch 缓存需要按上面命令下载／生成。

## 目录

```text
design/      结构设计文档
models/      LSNet-B/D/H 与公共层
tests/       结构单测
datasets/    数据下载脚本、划分清单与界面示例图（大体积原始数据未发布）
papers/      论文下载脚本、清单与阅读说明（PDF 未发布）
tools/       训练 patch 缓存、冒烟、评测、可视化脚本（报告排版草稿未发布）
runs/        初步 B/D/H checkpoint、训练日志与指标
runs100k/    最终 B/D/H（seed 0/1/2）权重、日志、汇总（主结果）
results/     实验汇总、定性对比、UI 截图
report/      课程报告插图与结构图来源说明
test_images/ 12 组人工 bicubic ×4 的 LR/HR 手动测试图
课程设计报告.docx  已隐去个人封面信息的课程设计报告
app.py       Web UI 服务（首次运行自动创建本地 data/）
train.py     训练/评测入口
```
