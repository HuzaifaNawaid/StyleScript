"""Module 4 T03 and a synthetic check of the S5 training path."""

import cv2
import numpy as np
import pytest
import torch

from models.discriminator import Discriminator, d_loss, g_adv_loss, inspector_metrics


def test_hinge_losses_and_metrics():
    real = torch.tensor([[2.0], [0.0]])
    fake = torch.tensor([[-2.0], [0.5]])
    assert d_loss(real, fake).item() == pytest.approx(1.25)
    assert g_adv_loss(fake).item() == pytest.approx(0.75)
    metrics = inspector_metrics(real, fake)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["real_to_fake_hinge_ratio"] == pytest.approx(2 / 3)


def test_train_and_generator_gradient_boundaries():
    torch.manual_seed(45)
    inspector = Discriminator(canvas_h=32, canvas_w=128)
    generator = torch.nn.Conv2d(1, 1, 3, padding=1)
    noise = torch.randn(2, 1, 32, 128)
    real = torch.ones_like(noise)
    fake = generator(noise).tanh()
    real_scores, fake_scores = inspector(real), inspector(fake.detach())
    assert real_scores.shape == fake_scores.shape == (2, 1)
    assert real_scores.dtype == torch.float32
    d_loss(real_scores, fake_scores).backward()
    assert all(parameter.grad is None for parameter in generator.parameters())
    assert all(torch.isfinite(p.grad).all() for p in inspector.parameters())

    inspector.zero_grad(set_to_none=True)
    inspector.eval().requires_grad_(False)
    buffers = [buffer.clone() for buffer in inspector.buffers()]
    g_adv_loss(inspector(generator(noise).tanh())).backward()
    assert generator.weight.grad.abs().sum() > 0
    assert torch.isfinite(generator.weight.grad).all()
    assert all(parameter.grad is None for parameter in inspector.parameters())
    assert all(torch.equal(a, b) for a, b in zip(buffers, inspector.buffers()))

    with pytest.raises(ValueError, match="Inspector expects"):
        inspector(torch.ones(2, 32, 128))


def test_synthetic_words_vs_noise():
    torch.manual_seed(45)
    real_images = []
    for index, word in enumerate(
        ("cat", "good", "small", "room", "paper", "seed", "near", "red")
    ):
        gray = np.full((32, 128), 255, np.uint8)
        cv2.putText(
            gray,
            word,
            (3 + index, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            15,
            2,
            cv2.LINE_AA,
        )
        real_images.append(gray)
    real = torch.from_numpy(np.stack(real_images))[:, None].float() / 127.5 - 1
    inspector = Discriminator(canvas_h=32, canvas_w=128)
    optimizer = torch.optim.Adam(inspector.parameters(), lr=2e-4, betas=(0.5, 0.999))

    for _ in range(18):
        optimizer.zero_grad(set_to_none=True)
        fake = torch.rand_like(real) * 2 - 1
        loss = d_loss(inspector(real), inspector(fake))
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()

    inspector.eval()
    with torch.no_grad():
        accuracy = inspector_metrics(
            inspector(real), inspector(torch.rand_like(real) * 2 - 1)
        )["accuracy"]
    assert accuracy >= 0.95
