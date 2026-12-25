# -*- coding: utf-8 -*-
"""LSNet-H：混合重参数融合网络。

每个 HRFB 含三个互补分支：
  A: 1x1 降维 -> 3x3 -> 1x1 升维（轻量 RFA / 蒸馏）
  B: 3x3 + 1x1 + identity（可重参数化）
  C: 7x7 深度可分离卷积 + 1x1（大感受野）
三支相加后 1x1 融合，再以 0.2 的残差缩放加回输入。4 个 HRFB 的输出
concat 后做 1x1 跨块聚合，再进入无 fusion 的 PixelShuffle 头。

推理时 HRFB.fuse() 把 Branch B 的 1x1 和 identity 精确融合进 3x3：
    K_fused[:, :, 1, 1] += K1[:, :, 0, 0] + I
    b_fused = b3 + b1
"""
import torch
import torch.nn as nn

from .common import (PixelShuffleHead, bicubic_upsample, conv)


class HighFrequencyResidualBlock(nn.Module):
    def __init__(self, channels: int = 64,
                 residual_scale: float = 0.2) -> None:
        super().__init__()
        c = channels
        mid = c // 2
        self.residual_scale = residual_scale

        # Branch A: 1x1 -> 3x3 -> 1x1
        self.a1 = conv(c, mid, 1)
        self.a2 = conv(mid, mid, 3)
        self.a3 = conv(mid, c, 1)

        # Branch B: 3x3 + 1x1 + identity
        self.b3 = conv(c, c, 3)
        self.b1 = conv(c, c, 1)

        # Branch C: depthwise 7x7 + 1x1
        self.c_dw = nn.Conv2d(c, c, 7, padding=3, groups=c, bias=True)
        self.c1 = conv(c, c, 1)

        self.fuse_conv = conv(c, c, 1)
        self.relu = nn.ReLU(inplace=True)
        self.fused = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.a3(self.relu(self.a2(self.relu(self.a1(x)))))

        b = self.b3(x)
        if not self.fused:
            b = b + self.b1(x) + x

        c = self.relu(self.c1(self.c_dw(x)))

        y = self.fuse_conv(a + b + c)
        return x + self.residual_scale * y

    @torch.no_grad()
    def fuse(self) -> None:
        """把 Branch B 的 1x1 与 identity 融合进 3x3，仅用于推理。"""
        if self.fused:
            return
        channels = self.b3.in_channels
        identity = torch.eye(channels, device=self.b3.weight.device,
                             dtype=self.b3.weight.dtype)
        self.b3.weight[:, :, 1, 1] += self.b1.weight[:, :, 0, 0] + identity
        self.b3.bias += self.b1.bias
        # 用无参数的 Identity 替换 b1；fused=True 时 forward 不再单独加 x，
        # 因为 identity 已经写进 3x3 的中心位置。
        self.b1 = nn.Identity()
        self.fused = True


class LSNetH(nn.Module):
    def __init__(self, scale: int = 4, num_features: int = 64,
                 num_blocks: int = 4) -> None:
        super().__init__()
        self.scale = scale
        self.num_blocks = num_blocks
        self.shallow = conv(1, num_features, 3)
        self.blocks = nn.ModuleList(
            [HighFrequencyResidualBlock(num_features) for _ in range(num_blocks)]
        )
        self.aggregate = nn.Sequential(
            conv(num_features * num_blocks, num_features, 1),
            nn.ReLU(inplace=True),
        )
        # H 已在 aggregate 中做了 256->64，不再需要头部 fusion。
        self.head = PixelShuffleHead(num_features, scale, fusion=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = bicubic_upsample(x, self.scale)
        y = self.relu(self.shallow(x))
        block_outputs = []
        for block in self.blocks:
            y = block(y)
            block_outputs.append(y)
        y = self.aggregate(torch.cat(block_outputs, dim=1))
        return base + self.head(y)

    @torch.no_grad()
    def fuse(self) -> "LSNetH":
        """推理前调用：融合所有 HRFB 的 Branch B。"""
        for block in self.blocks:
            block.fuse()
        return self
