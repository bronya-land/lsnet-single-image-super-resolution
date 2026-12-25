# -*- coding: utf-8 -*-
"""LSNet 结构单测（需要 torch）。"""
import pytest

torch = pytest.importorskip("torch")

from models import LSNetB, LSNetD, LSNetH, build_model, count_parameters


EXPECTED_PARAMS = {
    "LSNet-B": 282224,
    "LSNet-D": 260120,
    "LSNet-H": 304368,
}


@pytest.mark.parametrize("name", list(EXPECTED_PARAMS))
def test_parameter_count(name):
    model = build_model(name, scale=4)
    assert count_parameters(model) == EXPECTED_PARAMS[name]


@pytest.mark.parametrize("name", list(EXPECTED_PARAMS))
@pytest.mark.parametrize("scale", [2, 3, 4])
def test_output_shape(name, scale):
    model = build_model(name, scale=scale).eval()
    x = torch.rand(2, 1, 24, 24)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 1, 24 * scale, 24 * scale)
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("name", list(EXPECTED_PARAMS))
def test_has_no_batchnorm(name):
    model = build_model(name)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())


def test_h_fusion_is_exact():
    torch.manual_seed(0)
    model = LSNetH(scale=4).eval()
    x = torch.rand(2, 1, 32, 32)
    with torch.no_grad():
        y_before = model(x)
        model.fuse()
        y_after = model(x)

    assert count_parameters(model) == 287728
    max_diff = (y_before - y_after).abs().max().item()
    assert max_diff < 1e-5, "fusion mismatch: %.3e" % max_diff


def test_h_fuse_is_idempotent():
    model = LSNetH(scale=4).eval()
    model.fuse()
    model.fuse()
    assert count_parameters(model) == 287728
