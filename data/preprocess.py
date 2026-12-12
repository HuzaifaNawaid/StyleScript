"""Shared IAM word geometry and training augmentation (SRS §7.5)."""

from pathlib import Path
import random
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image
import torch


class BlankWord(ValueError):
    """The image has no detectable ink."""


class WordGeometry(NamedTuple):
    source_width: int
    fitted_width: int


def read_grayscale(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("L")


def ink_bounds(image: Image.Image) -> tuple[int, int, int, int]:
    pixels = np.asarray(image)
    if pixels.min() == pixels.max():
        raise BlankWord("Word image has no detectable ink.")
    _, mask = cv2.threshold(pixels, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    x, y, width, height = cv2.boundingRect(mask)
    return x, y, x + width, y + height


def crop_ink(image: Image.Image, margin: int) -> Image.Image:
    left, top, right, bottom = ink_bounds(image)
    return image.crop((
        max(0, left - margin), max(0, top - margin),
        min(image.width, right + margin), min(image.height, bottom + margin),
    ))


def augment_word(image: Image.Image, rng: random.Random, cfg: dict) -> Image.Image:
    stretch = cfg.get("aug_stretch", 0.10)
    width = max(1, round(image.width * rng.uniform(1 - stretch, 1 + stretch)))
    image = image.resize((width, image.height), Image.Resampling.BICUBIC)
    shear_limit = cfg.get("aug_shear", 0.08)
    shear = rng.uniform(-shear_limit, shear_limit)
    offset = round(abs(shear) * image.height)
    image = image.transform(
        (image.width + offset, image.height), Image.Transform.AFFINE,
        (1, -shear, min(0, shear * image.height), 0, 1, 0),
        resample=Image.Resampling.BICUBIC, fillcolor=255,
    )
    rotation = cfg.get("aug_rotation_deg", 3)
    image = image.rotate(
        rng.uniform(-rotation, rotation), Image.Resampling.BICUBIC, expand=True, fillcolor=255,
    )
    strength = cfg.get("aug_brightness_contrast", 0.10)
    contrast = rng.uniform(1 - strength, 1 + strength)
    brightness = rng.uniform(1 - strength, 1 + strength)
    return image.point([
        round(255 - min(255, 255 * ((255 - pixel) / 255) ** contrast * brightness))
        for pixel in range(256)
    ])


def preprocess_word(source: Path | str | Image.Image, cfg: dict, *, rng=None):
    """Return a float32 [1,H,W] word tensor and its geometry."""
    image = source.convert("L") if isinstance(source, Image.Image) else read_grayscale(Path(source))
    source_width = image.width
    margin = cfg.get("ink_margin", 2)
    crop = crop_ink(image, margin)
    if rng is not None:
        crop = crop_ink(augment_word(crop, rng, cfg), margin)
    width, height = cfg["canvas_w"], cfg["canvas_h"]
    scale = min(width / crop.width, height / crop.height)
    fitted_w = min(width, max(1, round(crop.width * scale)))
    fitted_h = min(height, max(1, round(crop.height * scale)))
    canvas = Image.new("L", (width, height), 255)
    resized = crop.resize((fitted_w, fitted_h), Image.Resampling.LANCZOS)
    canvas.paste(resized, (0, (height - fitted_h) // 2))
    tensor = torch.from_numpy(np.array(canvas, dtype=np.float32)).unsqueeze(0)
    return tensor.mul_(2 / 255).sub_(1), WordGeometry(source_width, fitted_w)


def to_grayscale(tensor: torch.Tensor) -> Image.Image:
    pixels = (tensor.detach().cpu().squeeze(0) + 1).mul(127.5).round().clamp(0, 255)
    return Image.fromarray(pixels.to(torch.uint8).numpy())
