"""Word Generator conditioned on ordered text, writer style, and Gaussian noise."""

import torch
from torch import nn
from torch.nn import functional as F

from models.text_encoder import TextEncoder, encode_word


SPATIAL_VARIANTS = ("baseline", "global-residual")
DECODER_COLUMNS = 16


class Generator(nn.Module):
    """Generate a batch of grayscale word canvases from the SRS inputs."""

    def __init__(self, cfg: dict):
        super().__init__()
        if (cfg["canvas_h"], cfg["canvas_w"]) != (32, 128):
            raise ValueError("The Generator decoder requires a 32 × 128 canvas.")

        self.max_len = cfg["max_len"]
        self.style_dim = cfg["style_dim"]
        self.noise_dim = cfg["noise_dim"]
        self.spatial_conditioning = cfg.get("spatial_conditioning", "baseline")
        if self.spatial_conditioning not in SPATIAL_VARIANTS:
            raise ValueError(f"Choose spatial_conditioning from {SPATIAL_VARIANTS}.")
        self.text_encoder = TextEncoder(cfg)

        projected_style_dim = 32
        channels = 128
        self.style_projection = nn.Linear(self.style_dim, projected_style_dim)
        self.position_projection = nn.Linear(
            cfg["emb_dim"] + projected_style_dim + self.noise_dim, channels,
        )
        self.context = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(channels, 128, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0)),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0)),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
            nn.Tanh(),
        )
        self.register_parameter("column_gain", None)
        if self.spatial_conditioning == "global-residual":
            # Deterministic initialization keeps the shared weights and RNG stream matched.
            gain = torch.linspace(0.05, 0.15, DECODER_COLUMNS).expand(channels, -1).clone()
            self.column_gain = nn.Parameter(gain)
            weights = 1 + torch.arange(self.max_len, dtype=torch.float32) / self.max_len
            self.register_buffer("position_weights", weights.view(1, 1, -1), persistent=False)
        self.float()

    def forward(
        self, ids: torch.Tensor, mask: torch.Tensor, style: torch.Tensor, noise: torch.Tensor,
    ) -> torch.Tensor:
        """Return float32 word images [B, 1, 32, 128] with white +1 and dark ink -1.

        Pass int64 IDs and a boolean mask [B, 10], a float32 style vector
        [B, 128], and caller-sampled float32 Gaussian noise [B, 10, 8].
        Place the inputs on the Generator's device. Values at masked text
        and noise positions are ignored.
        """
        if ids.ndim != 2 or ids.shape[1] != self.max_len or mask.shape != ids.shape:
            raise ValueError(f"Expected IDs and mask with matching shape [B, {self.max_len}].")
        batch_size = ids.shape[0]
        if style.shape != (batch_size, self.style_dim):
            raise ValueError(f"Expected style with shape [B, {self.style_dim}] for the same batch as IDs.")
        if noise.shape != (batch_size, self.max_len, self.noise_dim):
            raise ValueError(f"Expected noise with shape [B, {self.max_len}, {self.noise_dim}] for the same batch as IDs.")
        if ids.dtype != torch.long or mask.dtype != torch.bool:
            raise TypeError("Expected int64 IDs and a boolean mask.")
        if style.dtype != torch.float32 or noise.dtype != torch.float32:
            raise TypeError("Expected float32 style and noise tensors.")
        device = self.style_projection.weight.device
        if any(tensor.device != device for tensor in (ids, mask, style, noise)):
            raise ValueError("IDs, mask, style, and noise must be on the Generator's device.")

        padding = ~mask.unsqueeze(-1)
        text = self.text_encoder(ids.masked_fill(~mask, 0), mask)
        style_per_position = self.style_projection(style).unsqueeze(1).expand(-1, self.max_len, -1)
        positions = torch.cat((text, style_per_position, noise.masked_fill(padding, 0.0)), dim=-1)
        features = self.position_projection(positions).relu().masked_fill(padding, 0.0)
        context = self.context(features.transpose(1, 2))
        columns = F.interpolate(context, size=DECODER_COLUMNS, mode="linear", align_corners=False)
        if self.column_gain is not None:
            weights = self.position_weights * mask.unsqueeze(1)
            summary = (context * weights).sum(dim=2, keepdim=True) / weights.sum(dim=2, keepdim=True).clamp_min(1)
            columns = columns + summary * self.column_gain
        return self.decoder(columns.unsqueeze(2)).float()

    @torch.inference_mode()
    def generate_word(self, text: str, style: torch.Tensor, seed: int) -> torch.Tensor:
        """Generate one [1,32,128] word with seeded noise on the model's device."""
        ids, _, mask = encode_word(text, {"max_len": self.max_len})
        if style.shape == (self.style_dim,):
            style = style.unsqueeze(0)
        device = self.style_projection.weight.device
        rng = torch.Generator().manual_seed(seed)
        noise = torch.randn(1, self.max_len, self.noise_dim, generator=rng, dtype=torch.float32, device="cpu")
        return self(ids[None].to(device), mask[None].to(device), style.to(device), noise.to(device))[0]


def load_generator(state_dict, cfg, device="cpu"):
    """Build the configured architecture and strictly load its inference weights."""
    model = Generator(cfg)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval().requires_grad_(False)


if __name__ == "__main__":
    from data.loader import load_config

    model = Generator(load_config())
    count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"Generator trainable parameters: {count:,}")
