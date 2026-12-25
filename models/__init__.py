# -*- coding: utf-8 -*-
"""LSNet 模型注册表。"""
from .common import (PixelShuffleHead, ResidualBlock, SEBlock,
                     count_parameters)
from .lsnet_b import LSNetB
from .lsnet_d import LSNetD
from .lsnet_h import LSNetH

MODEL_REGISTRY = {
    "LSNet-B": LSNetB,
    "LSNet-D": LSNetD,
    "LSNet-H": LSNetH,
}
MODEL_ALIASES = {"B": "LSNet-B", "D": "LSNet-D", "H": "LSNet-H"}


def build_model(name: str, **kwargs):
    """按名称构建模型，例如 build_model('LSNet-B', scale=4)；也接受 B/D/H。"""
    name = MODEL_ALIASES.get(name, name)
    if name not in MODEL_REGISTRY:
        raise KeyError("unknown model %r, choices: %s"
                       % (name, ", ".join(MODEL_REGISTRY)))
    return MODEL_REGISTRY[name](**kwargs)


__all__ = [
    "LSNetB", "LSNetD", "LSNetH",
    "MODEL_REGISTRY", "build_model", "count_parameters",
    "PixelShuffleHead", "ResidualBlock", "SEBlock",
]
