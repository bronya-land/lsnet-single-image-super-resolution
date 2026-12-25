# -*- coding: utf-8 -*-
"""LSNet-D：渐进半蒸馏网络。

PDB（Progressive Distillation Block）把 IMDN 的“等分蒸馏”改成“逐级减半”：
    64 -> [32 emit | 32 keep] -> [16 emit | 16 keep] -> [8 emit | 8 keep]
    concat(32, 16, 8, 8) = 64 -> 1x1 -> SE -> + x

这样 concat 宽度恒为 C，后段通道更少，计算量低于等分方案；SE 负责把
不同感受野/不同深度的特征重新标定。
"""
import torch
import torch.nn as nn

from .common import (PixelShuffleHead, SEBlock, bicubic_upsample, conv)


class ProgressiveDistillBlock(nn.Module):
    def __init__(self, channels: int = 64, reduction: int = 8) -> None:
        super().__init__()
        if channels % 8 != 0:
            raise ValueError("channels must be divisible by 8")
        c = channels
        self.h = conv(c, c, 3)

        self.emit0 = conv(c // 2, c // 2, 3)
        self.keep0 = conv(c // 2, c // 2, 3)

        self.emit1 = conv(c // 4, c // 4, 3)
        self.keep1 = conv(c // 4, c // 4, 3)

        self.emit2 = conv(c // 8, c // 8, 3)
        self.keep2 = conv(c // 8, c // 8, 3)

        self.fuse = conv(c, c, 1)
        self.se = SEBlock(c, reduction)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        h = self.relu(self.h(x))

        # stage 0: 32 / 32
        keep, emit = torch.split(h, [c // 2, c // 2], dim=1)
        out0 = self.relu(self.emit0(emit))
        keep = self.relu(self.keep0(keep))

        # stage 1: 16 / 16
        keep, emit = torch.split(keep, [c // 4, c // 4], dim=1)
        out1 = self.relu(self.emit1(emit))
        keep = self.relu(self.keep1(keep))

        # stage 2: 8 / 8
        keep, emit = torch.split(keep, [c // 8, c // 8], dim=1)
        out2 = self.relu(self.emit2(emit))
        out3 = self.relu(self.keep2(keep))

        y = torch.cat([out0, out1, out2, out3], dim=1)
        y = self.fuse(y)
        y = self.se(y)
        return x + y


class LSNetD(nn.Module):
    def __init__(self, scale: int = 4, num_features: int = 64,
                 num_blocks: int = 3, reduction: int = 8) -> None:
        super().__init__()
        self.scale = scale
        self.shallow = conv(1, num_features, 3)
        self.body = nn.Sequential(
            *[ProgressiveDistillBlock(num_features, reduction)
              for _ in range(num_blocks)]
        )
        self.head = PixelShuffleHead(num_features, scale, fusion=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = bicubic_upsample(x, self.scale)
        y = self.relu(self.shallow(x))
        y = self.body(y)
        return base + self.head(y)
