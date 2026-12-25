# 数据集说明

## 目录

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
```

所有图片均为 HR 原图；训练/测试时用双三次下采样现场生成 LR，避免 LR/HR
配对文件带来的预处理差异。

## 来源

- DIV2K：<https://data.vision.ee.ethz.ch/cvl/DIV2K/>
  - `DIV2K_train_HR.zip`：800 张 2K 训练图
  - `DIV2K_valid_HR.zip`：100 张 2K 验证图
- 基准集：<https://github.com/jbhuang0604/SelfExSR>
  - 从仓库 zip 中抽取 `data/<name>/image_SRF_4/*_HR.png`
  - Set5=5，Set14=14，BSD100=100，Urban100=100
  - 抽取后按 `0001.png` 起顺序编号，保留 HR 原图。

## 下载

```bat
:: 全部（基准集、DIV2K valid、DIV2K train 依次下载）
python datasets/download_datasets.py --all --workers 8

:: 只下基准集（约 480 MB zip，解压后约 100 MB）
python datasets/download_datasets.py --benchmark

:: 只下 DIV2K valid（约 449 MB）
python datasets/download_datasets.py --div2k-valid --workers 8

:: 只下 DIV2K train（约 3.5 GB）
python datasets/download_datasets.py --div2k-train --workers 8

:: 校验数量
python datasets/download_datasets.py --verify-only
```

默认解压后删除压缩包；加 `--keep-archives` 可保留到 `datasets/_archives/`。
DIV2K 官方站点支持 Range，多线程分段下载；基准集 zip 不支持 Range，单流下载。

## 注意

- 下载中断后重新执行同一命令，脚本会重新下载未完成的压缩包；已解压的图片会跳过。
- 若 `manifest.json` 中某个计数与预期不符，重新执行对应命令即可。
- 课程实验建议固定 DIV2K train 的 400 张子集（如 0001–0400）作为训练集，
  余下 400 张留作快速验证/消融，避免小数据过拟合。
