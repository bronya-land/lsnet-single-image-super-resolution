# 轻量单图超分（Lightweight SISR）论文库

> 课程设计主题：**轻量级单图像超分辨率** · 下载日期：2026-12-04  
> 来源：arXiv 公开版本 · 共 **29 篇 / 约 206.5 MB** · 全部文件已校验（`%PDF` 头、字节数、清单哈希）

> 版权提示：论文版权归原作者与出版方所有。本目录仅用于课程设计的学习、复现与引用，请勿用于商业分发。

## 目录结构

```text
papers/
  01_surveys/       # 一、综述与问题定义
  02_baselines/     # 二、经典基线（非轻量，作对照）
  03_lightweight/   # 三、轻量高效架构（核心改造对象）
  04_transformer/   # 四、Transformer 方向
  05_realworld/     # 五、真实退化与感知质量
  06_benchmarks/    # 六、挑战赛与基准报告
  manifest.json     # 每篇论文的标题、作者、日期、大小、SHA-256、arXiv 链接
  _download_papers.py  # 可重复运行的下载脚本（断点续传/分段下载）
```

## 论文清单

### 一、综述与问题定义

先建立整体框架：SISR 的问题定义、退化模型、评价指标与代表性方法谱系。

| # | 论文（点击打开本地 PDF） | 第一作者 | 年份 | arXiv |
|---|--------------------------|----------|------|-------|
| 1 | [Deep Learning for Image Super-resolution: A Survey](01_surveys/deep_learning_sr_survey_1902.06068.pdf) | Wang et al. | 2019 | [1902.06068](https://arxiv.org/abs/1902.06068) |
| 2 | [A Deep Journey into Super-resolution: A survey](01_surveys/deep_journey_sr_survey_1904.07523.pdf) | Anwar et al. | 2019 | [1904.07523](https://arxiv.org/abs/1904.07523) |

### 二、经典基线（非轻量，作对照）

这些网络参数量大、推理慢，但结构清晰，适合作性能上界、教师模型与消融参照。

| # | 论文（点击打开本地 PDF） | 第一作者 | 年份 | arXiv |
|---|--------------------------|----------|------|-------|
| 3 | [Image Super-Resolution Using Deep Convolutional Networks](02_baselines/srcnn_1501.00092.pdf) | Dong et al. | 2014 | [1501.00092](https://arxiv.org/abs/1501.00092) |
| 4 | [Accurate Image Super-Resolution Using Very Deep Convolutional Networks](02_baselines/vdsr_1511.04587.pdf) | Kim et al. | 2015 | [1511.04587](https://arxiv.org/abs/1511.04587) |
| 5 | [Enhanced Deep Residual Networks for Single Image Super-Resolution](02_baselines/edsr_1707.02921.pdf) | Lim et al. | 2017 | [1707.02921](https://arxiv.org/abs/1707.02921) |
| 6 | [Image Super-Resolution Using Very Deep Residual Channel Attention Networks](02_baselines/rcan_1807.02758.pdf) | Zhang et al. | 2018 | [1807.02758](https://arxiv.org/abs/1807.02758) |

### 三、轻量高效架构（核心改造对象）

课程设计的主战场：亚像素上采样、递归/级联、信息蒸馏、重参数化、通道 shuffle、轻量注意力。

| # | 论文（点击打开本地 PDF） | 第一作者 | 年份 | arXiv |
|---|--------------------------|----------|------|-------|
| 7 | [Accelerating the Super-Resolution Convolutional Neural Network](03_lightweight/fsrcnn_1608.00367.pdf) | Dong et al. | 2016 | [1608.00367](https://arxiv.org/abs/1608.00367) |
| 8 | [Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network](03_lightweight/espcn_1609.05158.pdf) | Shi et al. | 2016 | [1609.05158](https://arxiv.org/abs/1609.05158) |
| 9 | [Fast, Accurate, and Lightweight Super-Resolution with Cascading Residual Network](03_lightweight/carn_1803.08664.pdf) | Ahn et al. | 2018 | [1803.08664](https://arxiv.org/abs/1803.08664) |
| 10 | [Fast and Accurate Single Image Super-Resolution via Information Distillation Network](03_lightweight/idn_1803.09454.pdf) | Hui et al. | 2018 | [1803.09454](https://arxiv.org/abs/1803.09454) |
| 11 | [Lightweight Image Super-Resolution with Information Multi-distillation Network](03_lightweight/imdn_1909.11856.pdf) | Hui et al. | 2019 | [1909.11856](https://arxiv.org/abs/1909.11856) |
| 12 | [Residual Feature Distillation Network for Lightweight Image Super-Resolution](03_lightweight/rfdn_2009.11551.pdf) | Liu et al. | 2020 | [2009.11551](https://arxiv.org/abs/2009.11551) |
| 13 | [Residual Local Feature Network for Efficient Super-Resolution](03_lightweight/rlfn_2205.07514.pdf) | Kong et al. | 2022 | [2205.07514](https://arxiv.org/abs/2205.07514) |
| 14 | [ShuffleMixer: An Efficient ConvNet for Image Super-Resolution](03_lightweight/shufflemixer_2205.15175.pdf) | Sun et al. | 2022 | [2205.15175](https://arxiv.org/abs/2205.15175) |
| 15 | [Efficient Long-Range Attention Network for Image Super-resolution](03_lightweight/elan_2203.06697.pdf) | Zhang et al. | 2022 | [2203.06697](https://arxiv.org/abs/2203.06697) |
| 16 | [Omni Aggregation Networks for Lightweight Image Super-Resolution](03_lightweight/omnisr_2304.10244.pdf) | Wang et al. | 2023 | [2304.10244](https://arxiv.org/abs/2304.10244) |
| 17 | [Blueprint Separable Residual Network for Efficient Image Super-Resolution](03_lightweight/bsrn_2205.05996.pdf) | Li et al. | 2022 | [2205.05996](https://arxiv.org/abs/2205.05996) |
| 18 | [AsConvSR: Fast and Lightweight Super-Resolution Network with Assembled Convolutions](03_lightweight/asconvsr_2305.03387.pdf) | Guo et al. | 2023 | [2305.03387](https://arxiv.org/abs/2305.03387) |
| 19 | [Swift Parameter-free Attention Network for Efficient Super-Resolution](03_lightweight/span_2311.12770.pdf) | Wan et al. | 2023 | [2311.12770](https://arxiv.org/abs/2311.12770) |

### 四、Transformer 方向

理解窗口注意力与 CNN 的差异，作为“精度—复杂度”对照，而非必须复现的对象。

| # | 论文（点击打开本地 PDF） | 第一作者 | 年份 | arXiv |
|---|--------------------------|----------|------|-------|
| 20 | [SwinIR: Image Restoration Using Swin Transformer](04_transformer/swinir_2108.10257.pdf) | Liang et al. | 2021 | [2108.10257](https://arxiv.org/abs/2108.10257) |

### 五、真实退化与感知质量

若系统面向手机照片、老照片等真实场景，需要盲退化建模与感知损失/GAN/感知指标。

| # | 论文（点击打开本地 PDF） | 第一作者 | 年份 | arXiv |
|---|--------------------------|----------|------|-------|
| 21 | [Learning a Single Convolutional Super-Resolution Network for Multiple Degradations](05_realworld/srmd_1712.06116.pdf) | Zhang et al. | 2017 | [1712.06116](https://arxiv.org/abs/1712.06116) |
| 22 | [Designing a Practical Degradation Model for Deep Blind Image Super-Resolution](05_realworld/bsrgan_2103.14006.pdf) | Zhang et al. | 2021 | [2103.14006](https://arxiv.org/abs/2103.14006) |
| 23 | [Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data](05_realworld/realesrgan_2107.10833.pdf) | Wang et al. | 2021 | [2107.10833](https://arxiv.org/abs/2107.10833) |
| 24 | [Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network](05_realworld/srgan_1609.04802.pdf) | Ledig et al. | 2016 | [1609.04802](https://arxiv.org/abs/1609.04802) |
| 25 | [ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks](05_realworld/esrgan_1809.00219.pdf) | Wang et al. | 2018 | [1809.00219](https://arxiv.org/abs/1809.00219) |
| 26 | [Perceptual Losses for Real-Time Style Transfer and Super-Resolution](05_realworld/perceptual_losses_1603.08155.pdf) | Johnson et al. | 2016 | [1603.08155](https://arxiv.org/abs/1603.08155) |
| 27 | [The Unreasonable Effectiveness of Deep Features as a Perceptual Metric](05_realworld/lpips_1801.03924.pdf) | Zhang et al. | 2018 | [1801.03924](https://arxiv.org/abs/1801.03924) |

### 六、挑战赛与基准报告

NTIRE 高效超分赛道给出了 params / FLOPs / runtime / PSNR 的统一口径，可直接对照实验设置。

| # | 论文（点击打开本地 PDF） | 第一作者 | 年份 | arXiv |
|---|--------------------------|----------|------|-------|
| 28 | [NTIRE 2022 Challenge on Efficient Super-Resolution: Methods and Results](06_benchmarks/ntire2022_efficient_sr_2205.05675.pdf) | Li et al. | 2022 | [2205.05675](https://arxiv.org/abs/2205.05675) |
| 29 | [The Ninth NTIRE 2024 Efficient Super-Resolution Challenge Report](06_benchmarks/ntire2024_efficient_sr_2404.10343.pdf) | Ren et al. | 2024 | [2404.10343](https://arxiv.org/abs/2404.10343) |

## 建议阅读顺序

1. **建立框架（1→6）**：先读两篇综述，再读 SRCNN / VDSR / EDSR / RCAN。重点弄清：bicubic 退化、PSNR/SSIM 的计算口径、残差学习与 BN 的作用。
2. **轻量主线（7→12）**：FSRCNN 与 ESPCN 解决“在低分辨率空间计算、最后上采样”的问题；CARN / IDN 引入级联与蒸馏；IMDN / RFDN 把蒸馏做得更细。这 6 篇最适合作为改造母本。
3. **效率前沿（13→19）**：RLFN 的重参数化、ShuffleMixer 的通道 split/shuffle、ELAN 的轻量长程注意力、OmniSR 的聚合、BSRN 的蓝图可分离卷积、AsConvSR 的组装卷积、SPAN 的无参注意力。
4. **真实场景（21→27）**：若系统要处理真实图片，读 SRMD / BSRGAN / Real-ESRGAN 的退化建模，以及 SRGAN / ESRGAN / 感知损失 / LPIPS 的感知质量评价；SwinIR（20）单独作为 Transformer 对照，重点看窗口注意力的复杂度。
5. **对照基准（28→29）**：按 NTIRE 报告的口径统计参数量、FLOPs、推理时间，保证你的对比表与公开结果可比。

## 适合“手动改结构”的母本与可改造点

| 母本 | 核心机制 | 可做的结构改动（示例） |
|------|----------|------------------------|
| ESPCN | 末端 PixelShuffle 亚像素卷积 | 改亚像素位置/数量、替换激活、加深特征提取、与残差结合 |
| FSRCNN | 末端反卷积 + 1×1 压缩 | 反卷积 vs PixelShuffle、压缩比、d 与 s 的取舍 |
| CARN | 级联残差 + 组卷积 | 级联连接方式、组数、去掉/保留 1×1 |
| IDN | 信息蒸馏 + 通道拆分 | 蒸馏阶段数、拆分比例、增强单元 |
| IMDN | IMDB 多蒸馏 + 对比度感知注意力 | 蒸馏通道数、注意力替换、IMDB 堆叠数 |
| RFDN | 残差特征注意力 RFA | RFA 分支数、残差缩放、浅层残差块 |
| RLFN | 重参数化残差块 | 训练/推理结构解耦、块组合方式 |
| ShuffleMixer | 通道 split/shuffle + 大核深度可分离 | 分组数、大核尺寸、与注意力混合 |
| ELAN | shift-conv + 轻量自注意力 | 注意力头数/窗口、卷积与注意力的比例 |
| SPAN | 无参注意力 SPAB | 注意力连接方式、与蒸馏块组合 |

## 对比实验设计建议（与课程设计要求对应）

- **数据**：训练用 DIV2K（可裁 64×64 patch）或小规模 T91/BSD200；测试用 Set5、Set14、BSD100、Urban100，报告 ×2 / ×3 / ×4。
- **指标**：Y 通道 PSNR/SSIM；参数量（M）、FLOPs（G，固定输入尺寸如 640×360）、单图延迟（ms，batch=1，注明 GPU/CPU）、显存占用。
- **公平性**：相同训练迭代/epoch、batch size、patch size、损失函数、随机种子；至少 3 次取均值与标准差；同一测试脚本、同一裁剪边界策略。
- **消融**：`基线 → +模块A → +模块B → 新结构` 逐级对比，每级只改一个变量；同时给出“参数量相近”和“推理时间相近”两种对照。
- **系统侧**：把最终模型导出 ONNX/TorchScript，UI 中显示放大前后对比、PSNR/SSIM、耗时；保留“快速模式/高质量模式”两档。

## 工程与复现资源

- BasicSR（训练/测试框架，含多种 SR 模型与指标实现）：<https://github.com/XPixelGroup/BasicSR>
- EDSR-PyTorch（经典 SR 训练代码）：<https://github.com/thstkdgus35/EDSR-PyTorch>
- SwinIR 官方实现：<https://github.com/JingyunLiang/SwinIR>
- Real-ESRGAN 官方实现：<https://github.com/xinntao/Real-ESRGAN>
- IMDN 官方实现：<https://github.com/Zheng222/IMDN>
- RFDN 官方实现：<https://github.com/njulj/RFDN>

## 校验与备注

- 全部 **29 篇均下载成功，无失败项**，因此没有需要手动下载的链接。
- 每篇论文的 `bytes` 与 `sha256` 见 `manifest.json`；如某文件损坏，可用 `python _download_papers.py <arXiv号>` 单独重下。
- arXiv 版本可能与会议 camera-ready 存在排版/编号差异，引用时请以正式出版版本为准。
- 下载环境对单连接限速，脚本用 4 线程 HTTP Range 分段下载；若网络环境不同，可调整 `NTHREADS` 与 `CHUNK`。
