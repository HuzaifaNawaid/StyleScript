import json
from pathlib import Path

import pytest
import torch
from torch import nn

from data.loader import load_config
from models.style_encoder import StyleEncoder
from models.writer_check import WriterCheck, load_frozen_writer_check, writer_loss


class StandInGenerator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.max_len, self.noise_dim = cfg["max_len"], cfg["noise_dim"]
        self.embed = nn.Embedding(27, cfg["emb_dim"], padding_idx=0)
        width = cfg["emb_dim"] + cfg["style_dim"] + self.noise_dim
        self.draw = nn.Linear(self.max_len * width, cfg["canvas_h"] * cfg["canvas_w"])
        self.shape = (1, cfg["canvas_h"], cfg["canvas_w"])

    def forward(self, ids, mask, style, noise):
        text = self.embed(ids) * mask.unsqueeze(-1)
        per_position = torch.cat((text, style.unsqueeze(1).expand(-1, self.max_len, -1), noise), dim=-1)
        return torch.tanh(self.draw(per_position.flatten(1))).reshape(-1, *self.shape)


def real_generator(cfg):
    module = pytest.importorskip("models.generator", reason="Zaid's Generator is not merged on this branch yet.")
    return module.Generator(cfg)


@pytest.fixture
def cfg():
    return {**load_config(Path(__file__).resolve().parents[1] / "config.yaml"), "emb_dim": 32, "noise_dim": 8}


@pytest.fixture
def frozen_writer_check(cfg, tmp_path):
    index = {f"{writer:03d}": writer for writer in range(6)}
    torch.manual_seed(1)
    model = WriterCheck(cfg, len(index))
    torch.save({"model": model.state_dict(), "writer_index": index,
                "body_config": {"style_groupnorm_groups": cfg["style_groupnorm_groups"],
                                "style_leaky_slope": cfg["style_leaky_slope"]}}, tmp_path / "best.pt")
    (tmp_path / "training_writer_index.json").write_text(json.dumps(index), encoding="utf-8")
    return load_frozen_writer_check(tmp_path / "best.pt", bind_loss=False)


@pytest.mark.parametrize("make_generator", [StandInGenerator, real_generator], ids=["stand_in", "zaid_generator"])
def test_style_loss_reaches_image_and_style_encoder_but_not_writer_check(cfg, frozen_writer_check, make_generator):
    torch.manual_seed(2)
    generator, style_encoder = make_generator(cfg), StyleEncoder(cfg)
    generator.train()
    style_encoder.train()
    batch = 4
    seeded = torch.Generator().manual_seed(3)
    refs = torch.rand(batch, 10, 1, 32, 128, generator=seeded).mul(2).sub(1)
    ids = torch.zeros(batch, 10, dtype=torch.long)
    ids[:, :4] = torch.randint(1, 27, (batch, 4), generator=seeded)
    mask = ids != 0
    noise = torch.randn(batch, 10, 8, generator=seeded)
    writer_idx = torch.tensor([0, 3, 5, 1])
    writer_weights = {name: value.clone() for name, value in frozen_writer_check.state_dict().items()}

    fake = generator(ids, mask, style_encoder(refs), noise)
    assert fake.shape == (batch, 1, 32, 128)
    fake.retain_grad()
    loss = writer_loss(fake, writer_idx, writer_check=frozen_writer_check)
    assert torch.isfinite(loss)
    loss.backward()

    assert fake.grad is not None and fake.grad.abs().sum() > 0
    for model in (style_encoder, generator):
        grads = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
        assert all(grad is not None and torch.isfinite(grad).all() for grad in grads)
        assert sum(float(grad.abs().sum()) for grad in grads) > 0
    assert not frozen_writer_check.training
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in frozen_writer_check.parameters())

    optimizer = torch.optim.Adam([*generator.parameters(), *style_encoder.parameters()], lr=1e-3)
    optimizer.step()
    assert all(torch.equal(writer_weights[name], value) for name, value in frozen_writer_check.state_dict().items())


def test_style_loss_rejects_missing_or_invalid_labels(cfg, frozen_writer_check):
    images = torch.zeros(2, 1, 32, 128)
    with pytest.raises(ValueError, match="IAM validation and test have none"):
        writer_loss(images, None, writer_check=frozen_writer_check)
    with pytest.raises(ValueError, match="training-writer indices"):
        writer_loss(images, torch.tensor([0, 6]), writer_check=frozen_writer_check)
