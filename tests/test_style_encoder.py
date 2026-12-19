from pathlib import Path

import pytest
import torch

from data.loader import load_config
from models.style_encoder import StyleEncoder, load_style_encoder


@pytest.fixture
def cfg():
    return load_config(Path(__file__).resolve().parents[1] / "config.yaml")


def refs_batch(batch, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(batch, 10, 1, 32, 128, generator=generator).mul(2).sub(1)


def test_style_vector_shape_and_finite(cfg):
    torch.manual_seed(0)
    model = StyleEncoder(cfg).eval()
    style = model(refs_batch(3, 1))
    assert style.shape == (3, 128) and style.dtype == torch.float32
    assert torch.isfinite(style).all()


def test_group_norm_and_no_batch_norm(cfg):
    model = StyleEncoder(cfg)
    kinds = {type(module).__name__ for module in model.modules()}
    assert "GroupNorm" in kinds and "BatchNorm2d" not in kinds
    convs = [module for module in model.modules() if isinstance(module, torch.nn.Conv2d)]
    assert [conv.out_channels for conv in convs] == [32, 64, 128, 256]
    assert all(conv.stride == (2, 2) for conv in convs)


def test_crop_shuffle_gives_same_style(cfg):
    torch.manual_seed(0)
    model = StyleEncoder(cfg).eval()
    refs = refs_batch(2, 2)
    order = torch.randperm(10, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        assert torch.allclose(model(refs), model(refs[:, order]), atol=1e-6)


def test_batch_items_are_independent(cfg):
    torch.manual_seed(0)
    model = StyleEncoder(cfg).eval()
    refs = refs_batch(2, 4)
    with torch.no_grad():
        assert torch.allclose(model(refs)[:1], model(refs[:1]), atol=1e-6)


def test_wrong_shapes_fail_clearly(cfg):
    model = StyleEncoder(cfg)
    with pytest.raises(ValueError, match="StyleEncoder expects"):
        model(torch.zeros(2, 9, 1, 32, 128))
    with pytest.raises(ValueError, match="StyleEncoder expects"):
        model(torch.zeros(2, 10, 32, 128))
    with pytest.raises(ValueError, match="StyleEncoder expects"):
        model(torch.zeros(2, 10, 1, 32, 128, dtype=torch.float64))


def test_loaded_encoder_is_in_eval_mode_and_fixed(cfg):
    torch.manual_seed(0)
    trained = StyleEncoder(cfg)
    model = load_style_encoder(trained.state_dict(), cfg)
    assert not model.training
    assert not any(parameter.requires_grad for parameter in model.parameters())
    refs = refs_batch(1, 5)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    first, second = model(refs), model(refs)
    assert torch.equal(first, second)
    assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())
