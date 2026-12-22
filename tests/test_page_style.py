import cv2
import numpy as np

from vision.page_builder import PageLayout
from vision.page_style import save_styled_png, style_page


def test_ruled_paper_and_blue_ink_survive_png_export(tmp_path):
    layout = PageLayout(height=48, width=64, margin=4, line_height=12)
    page = np.full((layout.height, layout.width), 255, dtype=np.uint8)
    page[8, 9] = 0

    styled = style_page(page, layout, template="ruled", ink="blue")
    assert tuple(styled[8, 9]) == (30, 64, 155)
    assert tuple(styled[15, 9]) == (202, 218, 237)
    assert tuple(styled[0, 0]) == (255, 255, 255)

    path = tmp_path / "ruled-blue.png"
    save_styled_png(styled, path)
    loaded = cv2.imdecode(
        np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
    )

    assert loaded is not None
    assert np.array_equal(cv2.cvtColor(loaded, cv2.COLOR_BGR2RGB), styled)


def test_default_style_preserves_grayscale_tones():
    layout = PageLayout(height=48, width=64, margin=4, line_height=12)
    page = np.full((layout.height, layout.width), 255, dtype=np.uint8)
    page[8, 9:12] = [0, 128, 255]

    styled = style_page(page, layout)

    assert np.array_equal(styled, np.repeat(page[..., None], 3, axis=2))
