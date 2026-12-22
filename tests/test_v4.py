from tests.test_vision import _photo
from vision.word_cutter import WordCutter
from vision.page_builder import PageBuilder, PageLayout
import cv2, pytest, numpy as np, torch


@pytest.fixture
def page(tmp_path):
    path = tmp_path / "sample.png"
    cv2.imwrite(str(path), _photo())
    cutter = WordCutter(canvas_h=32, canvas_w=128, num_refs=10)
    return path, cutter, [b for _, b in cutter.propose(path)[3][:10]]


def test_manual(page):
    p, c, b = page
    t, _, report = c.cut(p, b)
    assert torch.equal(t, c.cut(p)[0]) and report["mode"] == "manual"


def test_duplicate(page):
    p, c, b = page
    with pytest.raises(ValueError, match="Overlapping"):
        c.cut(p, b[:1] * 10)


def test_empty(page):
    p, c, b = page
    cv2.imwrite(str(p), np.full((150, 200), 255, np.uint8))
    with pytest.raises(ValueError, match="Need 10"):
        c.cut(p)


def test_a4(page):
    p, c, b = page
    builder = PageBuilder(canvas_h=32, canvas_w=128, layout=PageLayout())
    image = builder.build(list(c.cut(p)[0]), [0] * 11, 42)
    assert image.shape == (1754, 1240) and image.dtype == np.uint8 and image.min() < 100
