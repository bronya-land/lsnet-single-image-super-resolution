# -*- coding: utf-8 -*-
"""LSNet-B：基础残差子像素网络。

结构：
    shallow 3x3(1->64)
    -> 3 x ResidualBlock(64)
    -> PixelShuffleHead(64, x4)
    -> + bicubic 底图

定位：ESPCN 的 PixelShuffle 上采样 + EDSR 式残差块，作为同参数预算下的
受控基线。它不包含任何蒸馏、重参数化或大核分支。
"""
import torch
import torch.nn as nn

from .common import (PixelShuffleHead, ResidualBlock, bicubic_upsample, conv)


class LSNetB(nn.Module):
    def __init__(self, scale: int = 4, num_features: int = 64,
                 num_blocks: int = 3) -> None:
        super().__init__()
        self.scale = scale
        self.shallow = conv(1, num_features, 3)
        self.body = nn.Sequential(
            *[ResidualBlock(num_features) for _ in range(num_blocks)]
        )
        self.head = PixelShuffleHead(num_features, scale, fusion=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = bicubic_upsample(x, self.scale)
        y = self.relu(self.shallow(x))
        y = self.body(y)
        return base + self.head(y)
