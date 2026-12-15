"""Preview StyleScript paper and ink choices using sample lettering."""

import argparse
import re
from pathlib import Path

import cv2
import numpy as np

from data.loader import load_config
from vision.page_builder import PageBuilder, PageLayout
from vision.page_style import INK_COLORS, PAPER_COLORS, save_styled_png, style_page


DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


def _split_text(text: str, max_len: int) -> tuple[list[str], list[int]]:
    """Return preview words and the newline counts between and around them."""
    word_pattern = re.compile(rf"[a-z]{{1,{max_len}}}")
    words = []
    breaks = []
    previous_end = 0
    for match in re.finditer(r"\S+", text):
        word = match.group()
        if not word_pattern.fullmatch(word):
            raise ValueError(f"{word!r} must contain 1 to {max_len} lowercase letters.")

        breaks.append(text[previous_end:match.start()].count("\n"))
        words.append(word)
        previous_end = match.end()

    if not words:
        raise ValueError("Enter at least one word.")
    breaks.append(text[previous_end:].count("\n"))
    return words, breaks


def _draw_sample_word(text: str, canvas_h: int, canvas_w: int) -> np.ndarray:
    """Draw a sample word in the Page Builder's normalized grayscale format."""
    gray = np.full((canvas_h, canvas_w), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.8
    thickness = 2
    margin = 4
    available_width = canvas_w - 2 * margin
    (width, _), _ = cv2.getTextSize(text, font, scale, thickness)
    if width > available_width:
        scale *= available_width / width

    cv2.putText(gray, text, (margin, 3 * canvas_h // 4), font, scale, 0, thickness, cv2.LINE_AA)
    return gray[None].astype(np.float32) / 127.5 - 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True, help="lowercase words to print")
    parser.add_argument("--paper", choices=PAPER_COLORS, default="plain")
    parser.add_argument("--ink", choices=INK_COLORS, default="black")
    parser.add_argument("--out", type=Path, default=Path("preview.png"), help="output PNG")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="project config")
    args = parser.parse_args()

    try:
        config = load_config(str(args.config))
        canvas_h, canvas_w = config["canvas_h"], config["canvas_w"]
        layout = PageLayout(**config.get("page", {}))
        builder = PageBuilder(canvas_h=canvas_h, canvas_w=canvas_w, layout=layout)
        words, breaks = _split_text(args.text, config["max_len"])
        word_images = [_draw_sample_word(word, canvas_h, canvas_w) for word in words]
        page = builder.build(word_images, breaks, seed=7)
        styled = style_page(page, layout, template=args.paper, ink=args.ink)
        save_styled_png(styled, args.out)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    print(f"Saved preview to {args.out.resolve()}")


if __name__ == "__main__":
    main()
