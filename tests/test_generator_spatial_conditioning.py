import json
import os
from pathlib import Path

import pytest
import torch

import models
from data.loader import load_config
from models.generator import Generator, SPATIAL_VARIANTS
from models.generator_s3_spatial import baseline_last_conditioned_column
from tests.test_generator import word_inputs


@pytest.fixture
def pair():
    cfg = load_config()
    torch.manual_seed(45)
    baseline = Generator(cfg)
    torch.manual_seed(45)
    residual = Generator({**cfg, "spatial_conditioning": "global-residual"})
    return cfg, baseline, residual


def test_legacy_checkpoint_and_paired_initialization(pair, tmp_path):
    cfg, baseline, residual = pair
    path = tmp_path / "legacy.pt"
    torch.save({"model": baseline.state_dict()}, path)
    legacy = torch.load(path, map_location="cpu", weights_only=True)["model"]
    explicit = Generator({**cfg, "spatial_conditioning": "baseline"})
    explicit.load_state_dict(legacy, strict=True)
    assert explicit.state_dict().keys() == legacy.keys()
    assert set(residual.state_dict()) - set(legacy) == {"column_gain"}
    for name, value in legacy.items():
        assert torch.equal(value, residual.state_dict()[name])
    assert sum(p.numel() for p in baseline.parameters()) == 318_145
    assert sum(p.numel() for p in residual.parameters()) == 320_193
    with pytest.raises(RuntimeError, match="column_gain"):
        residual.load_state_dict(legacy, strict=True)


@pytest.mark.parametrize("condition", ["text_order", "style", "noise"])
def test_conditioning_has_a_path_to_every_decoder_column_and_the_far_edge(pair, condition):
    cfg, baseline, residual = pair
    ids, mask, style, noise = word_inputs(["cat"], cfg)
    if condition == "text_order":
        changed = (ids[:, [1, 0, *range(2, ids.shape[1])]], mask, style, noise)
    elif condition == "style":
        changed = (ids, mask, -style, noise)
    else:
        changed = (ids, mask, style, -noise)
    cutoff = baseline_last_conditioned_column(3) + 1
    columns = []
    hook = residual.decoder.register_forward_pre_hook(lambda _, args: columns.append(args[0]))
    try:
        with torch.no_grad():
            left, right = baseline(ids, mask, style, noise), baseline(*changed)
            a, b = residual(ids, mask, style, noise), residual(*changed)
    finally:
        hook.remove()
    assert torch.equal(left[..., cutoff:], right[..., cutoff:])
    assert torch.all((columns[0] - columns[1]).abs().amax(dim=(0, 1, 2)) > 1e-7)
    stripes = (a - b).abs().reshape(1, 1, 32, 16, 8)
    assert torch.all(stripes.amax(dim=(0, 1, 2, 4)) > 1e-8)
    assert (a[..., -1] - b[..., -1]).abs().max() > 1e-8
    assert a.shape == (1, 1, 32, 128) and a.dtype == torch.float32
    assert torch.isfinite(a).all() and a.min() >= -1 and a.max() <= 1


def test_residual_is_invariant_to_values_in_padding(pair):
    cfg, _, residual = pair
    ids, mask, style, noise = word_inputs(["a", "book"], cfg)
    with torch.no_grad():
        original = residual(ids, mask, style, noise)
        changed = residual(ids.masked_fill(~mask, 99), mask, style,
                           noise.masked_fill(~mask.unsqueeze(-1), 1000))
    assert torch.equal(original, changed)


def test_gradient_from_the_legacy_tail_reaches_valid_inputs(pair):
    cfg, _, residual = pair
    ids, mask, style, noise = word_inputs(["one", "cat"], cfg)
    noise.requires_grad_()
    style.requires_grad_()
    tail = residual(ids, mask, style, noise)[..., baseline_last_conditioned_column(3) + 1:]
    tail.square().mean().backward()
    for grad in (residual.text_encoder.embedding.weight.grad, residual.position_projection.weight.grad,
                 residual.decoder[-2].weight.grad, residual.column_gain.grad, style.grad, noise.grad[mask]):
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert noise.grad[~mask].count_nonzero() == 0


@pytest.mark.parametrize("variant", SPATIAL_VARIANTS)
def test_module3_style_encoder_and_frozen_writer_check(variant, tmp_path, monkeypatch):
    module3 = os.environ.get("STYLESCRIPT_MODULE3_ROOT")
    if module3:
        monkeypatch.setattr(models, "__path__", [*models.__path__, str(Path(module3) / "models")])
    style_module = pytest.importorskip("models.style_encoder", reason="Provide Amaan's Module 3 source separately.")
    judge_module = pytest.importorskip("models.writer_check", reason="Provide Amaan's Module 3 source separately.")
    cfg = {**load_config(), "style_groupnorm_groups": 8, "style_leaky_slope": 0.2,
           "spatial_conditioning": variant}
    torch.manual_seed(45)
    generator = Generator(cfg)
    encoder = style_module.StyleEncoder(cfg)
    index = {"001": 0, "002": 1}
    ckpt = tmp_path / "best.pt"
    torch.save({"model": judge_module.WriterCheck(cfg, len(index)).state_dict(), "writer_index": index,
                "body_config": {key: cfg[key] for key in ("style_groupnorm_groups", "style_leaky_slope")}}, ckpt)
    (tmp_path / "training_writer_index.json").write_text(json.dumps(index))
    writer = judge_module.load_frozen_writer_check(ckpt, bind_loss=False)
    weights = {name: value.clone() for name, value in writer.state_dict().items()}
    ids, mask, _, noise = word_inputs(["one", "cat"], cfg)
    refs = torch.rand(2, 10, 1, 32, 128).mul(2).sub(1)
    fake = generator(ids, mask, encoder(refs), noise)
    fake.retain_grad()
    loss = judge_module.writer_loss(fake, torch.tensor([0, 1]), writer_check=writer)
    assert torch.isfinite(loss)
    loss.backward()
    for grad in (fake.grad, encoder.project.weight.grad, generator.text_encoder.embedding.weight.grad,
                 generator.decoder[-2].weight.grad):
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert not writer.training and all(p.grad is None and not p.requires_grad for p in writer.parameters())
    assert all(torch.equal(value, weights[name]) for name, value in writer.state_dict().items())
