"""Style Encoder: ten reference word crops to one style vector (SRS 4.5, M3-T1)."""

import torch
from torch import nn


BODY_CHANNELS = (32, 64, 128, 256)


def check_word_images(images, name):
    if images.ndim != 4 or images.shape[1:] != (1, 32, 128) or images.dtype != torch.float32:
        raise ValueError(f"{name} expects float32 word images [B,1,32,128], got {tuple(images.shape)} {images.dtype}.")


class StyleBody(nn.Module):
    """Shared per-image CNN: four stride-2 GroupNorm blocks, then global average pool to 256."""

    def __init__(self, cfg):
        super().__init__()
        layers, channels = [], 1
        for width in BODY_CHANNELS:
            layers += [
                nn.Conv2d(channels, width, 3, stride=2, padding=1),
                nn.GroupNorm(cfg["style_groupnorm_groups"], width),
                nn.LeakyReLU(cfg["style_leaky_slope"]),
            ]
            channels = width
        self.features = nn.Sequential(*layers)
        self.out_dim = channels

    def forward(self, images):
        return self.features(images).mean(dim=(2, 3))


class StyleEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_refs = cfg["num_refs"]
        self.style_dim = cfg["style_dim"]
        self.body = StyleBody(cfg)
        self.project = nn.Linear(self.body.out_dim, self.style_dim)

    def forward(self, refs):
        expected = (self.num_refs, 1, 32, 128)
        if refs.ndim != 5 or refs.shape[1:] != expected or refs.dtype != torch.float32:
            raise ValueError(
                f"StyleEncoder expects float32 refs [B,{self.num_refs},1,32,128], got {tuple(refs.shape)} {refs.dtype}."
            )
        batch = refs.shape[0]
        per_crop = self.project(self.body(refs.reshape(batch * self.num_refs, 1, 32, 128)))
        style = per_crop.reshape(batch, self.num_refs, self.style_dim).mean(dim=1)
        if style.shape != (batch, self.style_dim):
            raise RuntimeError(f"StyleEncoder produced {tuple(style.shape)}, expected [{batch},{self.style_dim}].")
        return style


def load_style_encoder(state_dict, cfg, device="cpu"):
    """Build an inference Style Encoder: eval mode, weights fixed."""
    model = StyleEncoder(cfg)
    model.load_state_dict(state_dict)
    return model.to(device).eval().requires_grad_(False)
