"""StyleScript Inspector and adversarial loss functions (M4-T1, M4-T2)."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm


class Discriminator(nn.Module):
    """Return a raw real/fake logit per grayscale word."""

    def __init__(self, *, canvas_h: int, canvas_w: int) -> None:
        super().__init__()
        self.image_shape = (1, canvas_h, canvas_w)
        layers = []
        channels = (1, 64, 128, 256, 256)
        for in_channels, out_channels in zip(channels, channels[1:]):
            layers.extend(
                (
                    spectral_norm(nn.Conv2d(in_channels, out_channels, 4, 2, 1)),
                    nn.LeakyReLU(0.2),
                )
            )
        self.features = nn.Sequential(*layers)
        self.score = spectral_norm(nn.Linear(channels[-1], 1))

    def forward(self, image: Tensor) -> Tensor:
        if (
            not isinstance(image, Tensor)
            or image.ndim != 4
            or tuple(image.shape[1:]) != self.image_shape
            or image.shape[0] == 0
            or image.dtype != torch.float32
        ):
            raise ValueError(
                f"Inspector expects nonempty float32 [B,{','.join(map(str, self.image_shape))}]."
            )
        return self.score(self.features(image).mean(dim=(2, 3)))


def _check_logits(logits: Tensor) -> None:
    if (
        not isinstance(logits, Tensor)
        or logits.ndim != 2
        or logits.shape[0] == 0
        or logits.shape[1] != 1
    ):
        raise ValueError("Inspector losses expect raw logits shaped [B,1].")


def _hinge_terms(real: Tensor, fake: Tensor) -> tuple[Tensor, Tensor]:
    _check_logits(real)
    _check_logits(fake)
    return F.relu(1 - real).mean(), F.relu(1 + fake).mean()


def d_loss(real: Tensor, fake: Tensor) -> Tensor:
    """Inspector hinge loss over real and detached-generator logits."""
    real_term, fake_term = _hinge_terms(real, fake)
    return real_term + fake_term


def g_adv_loss(fake: Tensor) -> Tensor:
    """Adversarial generator loss over logits linked to generated images."""
    _check_logits(fake)
    return -fake.mean()


@torch.no_grad()
def inspector_metrics(real: Tensor, fake: Tensor) -> dict[str, float]:
    """Summarize one Inspector step for the trainer's TensorBoard writer."""
    real_term, fake_term = _hinge_terms(real, fake)
    return {
        "accuracy": ((real >= 0).float().mean() + (fake < 0).float().mean())
        .mul(0.5)
        .item(),
        "mean_real_logit": real.mean().item(),
        "mean_fake_logit": fake.mean().item(),
        "real_to_fake_hinge_ratio": (real_term / fake_term.clamp_min(1e-6)).item(),
        "real_hinge": real_term.item(),
        "fake_hinge": fake_term.item(),
    }
