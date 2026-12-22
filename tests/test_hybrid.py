from vision.hybrid import HybridCutter
import numpy as np
import cv2
from tests.test_vision import _photo


def test_hybrid_on_rendered_text(tmp_path):
    p = tmp_path / "sample.png"
    cv2.imwrite(str(p), _photo())
    c = HybridCutter(canvas_h=32, canvas_w=128, num_refs=10)
    gray, mask, angle, items = c.propose(p)
    assert len(items) >= 10
    assert c.cut(p)[0].shape == (10, 1, 32, 128)
