# -*- coding: utf-8 -*-
"""LSNet 系列共用的层与工具。

约定：
- 输入/输出均为单通道 Y 图，数值范围 [0, 1]；
- 网络中不使用 BatchNorm；
- 上采样头输出的是残差，最终由模型加上双三次插值底图。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(in_channels: int, out_channels: int, kernel_size: int = 3,
         bias: bool = True) -> nn.Conv2d:
    """same padding 的普通卷积。"""
    padding = kernel_size // 2
    return nn.Conv2d(in_channels, out_channels, kernel_size,
                     padding=padding, bias=bias)


class SEBlock(nn.Module):
    """轻量通道注意力：全局平均池化 + 两层 1x1 卷积。"""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = F.adaptive_avg_pool2d(x, 1)
        scale = F.relu(self.fc1(scale), inplace=True)
        scale = torch.sigmoid(self.fc2(scale))
        return x * scale


class ResidualBlock(nn.Module):
    """LSNet-B 的基础残差块：Conv-ReLU-Conv + 恒等短路。

    注意：残差相加后不再接 ReLU，否则会破坏“残差”语义。
    """

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.conv1 = conv(channels, channels, 3)
        self.conv2 = conv(channels, channels, 3)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.relu(self.conv1(x))
        y = self.conv2(y)
        return x + y


class PixelShuffleHead(nn.Module):
    """轻量上采样头。

    fusion=True  : 64->64 3x3 -> 64->32 3x3 -> 32->r^2 3x3 -> PixelShuffle
    fusion=False : 直接 64->32 3x3 -> 32->r^2 3x3 -> PixelShuffle
    后者供 LSNet-H 使用，因为 H 已在 body 末尾做了跨块聚合。
    """

    def __init__(self, channels: int = 64, scale: int = 4,
                 fusion: bool = True) -> None:
        super().__init__()
        if scale < 1:
            raise ValueError("scale must be >= 1")
        self.scale = scale
        self.fusion = conv(channels, channels, 3) if fusion else None
        self.compress = conv(channels, 32, 3)
        self.expand = conv(32, scale * scale, 3)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fusion is not None:
            x = self.relu(self.fusion(x))
        x = self.relu(self.compress(x))
        x = self.expand(x)
        return F.pixel_shuffle(x, self.scale)


def bicubic_upsample(x: torch.Tensor, scale: int) -> torch.Tensor:
    """与训练时 LR 生成方式一致的双三次底图。"""
    return F.interpolate(x, scale_factor=scale, mode="bicubic",
                         align_corners=False)


def count_parameters(model: nn.Module) -> int:
    """可训练参数总量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
