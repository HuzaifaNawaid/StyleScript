"""Lay out ordered word images on one page and export grayscale PNG (FR-06/07)."""

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import cv2
import numpy as np
import torch


@dataclass(frozen=True)
class PageLayout:
    """Proposed page settings to merge into the team's existing config.yaml."""

    height: int = 1754
    width: int = 1240
    margin: int = 100
    line_height: int = 96
    word_scale: float = 2.0
    word_gap: int = 20
    ink_threshold: float = 0.55
    baseline_jitter: int = 3
    spacing_jitter: int = 4
    size_jitter: float = 0.04
    rotation_deg: float = 1.5

    def __post_init__(self) -> None:
        if self.margin < 0 or min(self.height, self.width) <= 2 * self.margin:
            raise ValueError("The page must have a positive area inside its margins.")
        if self.line_height < 1 or self.word_scale <= 0 or self.word_gap < 0:
            raise ValueError("Check line height, word scale, and word gap.")
        if not -1 < self.ink_threshold < 1:
            raise ValueError("The ink threshold must be between -1 and +1.")
        if min(self.baseline_jitter, self.spacing_jitter) < 0:
            raise ValueError("Pixel jitter values must be nonnegative.")
        if not 0 <= self.size_jitter < 1 or not 0 <= self.rotation_deg <= 10:
            raise ValueError("Check size jitter and rotation settings.")


class PageBuilder:
    def __init__(self, *, canvas_h: int, canvas_w: int, layout: PageLayout) -> None:
        self.image_shape = (1, canvas_h, canvas_w)
        self.layout = layout

    def build(
        self,
        word_images: Sequence[torch.Tensor | np.ndarray],
        breaks: Sequence[int],
        seed: int,
    ) -> np.ndarray:
        """Use N+1 newline counts, before each word and then after the last word."""
        if len(word_images) == 0:
            raise ValueError("Page Builder needs at least one generated word.")
        if len(breaks) != len(word_images) + 1 or any(
            isinstance(count, bool) or not isinstance(count, Integral) or count < 0
            for count in breaks
        ):
            raise ValueError(
                "Pass N+1 nonnegative newline counts for N generated words."
            )

        layout = self.layout
        rng = np.random.default_rng(seed)
        page = np.ones((layout.height, layout.width), dtype=np.float32)
        right = layout.width - layout.margin
        bottom = layout.height - layout.margin
        x = layout.margin
        line_top = layout.margin
        for index, (image, count) in enumerate(zip(word_images, breaks), start=1):
            if count:
                line_top += count * layout.line_height
                x = layout.margin
            word = self._prepare_word(image, index, rng)
            height, width = word.shape
            if width > right - layout.margin or height > layout.line_height:
                raise ValueError(
                    f"Word {index} is too large for the configured page layout."
                )
            if x + width > right:
                line_top += layout.line_height
                x = layout.margin

            baseline = layout.line_height - layout.baseline_jitter - 1
            drift = int(
                rng.integers(-layout.baseline_jitter, layout.baseline_jitter + 1)
            )
            offset = int(
                np.clip(baseline - height + 1 + drift, 0, layout.line_height - height)
            )
            y = line_top + offset
            if y + height > bottom:
                raise ValueError(
                    f"Text is too long for one page. Word {index} does not fit."
                )
            page[y : y + height, x : x + width] = word
            spacing = int(
                rng.integers(-layout.spacing_jitter, layout.spacing_jitter + 1)
            )
            x += width + max(0, layout.word_gap + spacing)

        if line_top + breaks[-1] * layout.line_height >= bottom:
            raise ValueError("The final line breaks do not fit on one page.")
        return np.rint((page + 1) * 127.5).astype(np.uint8)

    def _prepare_word(
        self,
        image: torch.Tensor | np.ndarray,
        index: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()
        if (
            not isinstance(image, np.ndarray)
            or image.shape != self.image_shape
            or image.dtype != np.float32
        ):
            raise ValueError(
                f"Word {index} must be float32 with shape {self.image_shape}."
            )
        if not np.isfinite(image).all() or image.min() < -1 or image.max() > 1:
            raise ValueError(
                f"Word {index} must contain finite grayscale values in [-1, 1]."
            )

        layout = self.layout
        word = image[0]
        ink = (word < layout.ink_threshold).astype(np.uint8)
        x, y, width, height = cv2.boundingRect(ink)
        if width == 0:
            raise ValueError(
                f"Word {index} contains no visible ink. Try regenerating it."
            )
        height_limit, width_limit = word.shape
        # Retain a one-pixel border for antialiased edges before scaling.
        word = word[
            max(0, y - 1) : min(height_limit, y + height + 1),
            max(0, x - 1) : min(width_limit, x + width + 1),
        ]
        scale = layout.word_scale * (
            1 + rng.uniform(-layout.size_jitter, layout.size_jitter)
        )
        height, width = (max(1, round(side * scale)) for side in word.shape)
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        word = cv2.resize(word, (width, height), interpolation=interpolation)

        if not layout.rotation_deg:
            return word
        angle = rng.uniform(-layout.rotation_deg, layout.rotation_deg)
        matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1)
        cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
        new_w = int(np.ceil(width * cosine + height * sine))
        new_h = int(np.ceil(height * cosine + width * sine))
        matrix[:, 2] += ((new_w - width) / 2, (new_h - height) / 2)
        return cv2.warpAffine(word, matrix, (new_w, new_h), borderValue=1.0)


def save_png(page: np.ndarray, path: str | Path) -> None:
    """Save the page array while the inference pipeline retains output ownership."""
    if not isinstance(page, np.ndarray) or page.ndim != 2 or page.dtype != np.uint8:
        raise ValueError("PNG export expects a grayscale uint8 page.")
    if Path(path).suffix.lower() != ".png":
        raise ValueError("Choose an output path ending in .png.")
    success, encoded = cv2.imencode(".png", page)
    if not success:
        raise OSError("Could not encode the page as PNG.")
    Path(path).write_bytes(encoded.tobytes())
