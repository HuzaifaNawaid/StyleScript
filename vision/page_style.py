"""Apply paper and ink choices to a generated grayscale page."""

from pathlib import Path

import cv2
import numpy as np

from vision.page_builder import PageLayout

PAPER_COLORS = {
    "plain": (255, 255, 255),
    "cream": (255, 249, 232),
    "ruled": (255, 255, 255),
}
INK_COLORS = {
    "black": (0, 0, 0),
    "blue": (30, 64, 155),
    "red": (165, 38, 42),
}
RULE_COLOR = (202, 218, 237)


def render_paper(layout: PageLayout, template: str) -> np.ndarray:
    """Create an RGB background matching the page layout."""
    if template not in PAPER_COLORS:
        choices = ", ".join(PAPER_COLORS)
        raise ValueError(f"Unknown paper template {template!r}. Choose from {choices}.")

    paper = np.empty((layout.height, layout.width, 3), dtype=np.uint8)
    paper[:] = PAPER_COLORS[template]

    if template == "ruled":
        first_rule = layout.margin + layout.line_height - 1
        bottom = layout.height - layout.margin
        right = layout.width - layout.margin
        paper[first_rule : bottom : layout.line_height, layout.margin : right] = (
            RULE_COLOR
        )

    return paper


def style_page(
    page: np.ndarray,
    layout: PageLayout,
    *,
    template: str = "plain",
    ink: str = "black",
) -> np.ndarray:
    """Blend the grayscale strokes onto a fresh RGB paper background."""
    if (
        not isinstance(page, np.ndarray)
        or page.dtype != np.uint8
        or page.shape != (layout.height, layout.width)
    ):
        raise ValueError("Expected a grayscale uint8 page matching the page layout.")

    if ink not in INK_COLORS:
        choices = ", ".join(INK_COLORS)
        raise ValueError(f"Unknown ink color {ink!r}. Choose from {choices}.")

    paper = render_paper(layout, template).astype(np.float32)
    ink_color = np.asarray(INK_COLORS[ink], dtype=np.float32)
    # White in the original shows the paper. Darker strokes show more ink.
    ink_amount = 1.0 - page[..., None].astype(np.float32) / 255.0
    styled_page = paper * (1.0 - ink_amount) + ink_color * ink_amount
    return np.rint(styled_page).astype(np.uint8)


def save_styled_png(page: np.ndarray, path: str | Path) -> None:
    """Save an RGB image as a PNG with the correct color order."""
    if (
        not isinstance(page, np.ndarray)
        or page.ndim != 3
        or page.shape[2] != 3
        or page.dtype != np.uint8
        or page.size == 0
    ):
        raise ValueError("Expected a nonempty RGB uint8 image.")

    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ValueError("Choose an output path ending in .png.")

    bgr_page = cv2.cvtColor(page, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(".png", bgr_page)
    if not success:
        raise OSError("Could not encode the image as PNG.")
    path.write_bytes(encoded.tobytes())
