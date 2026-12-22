import pytest, json, torch
import numpy as np
from demo import fixture, BLOCKS, tokens
from vision.assignment import build_assignment, word_mask
from vision.refine import quality


def test_multi(tmp_path):
    blocks = BLOCKS * 3
    pages = build_assignment(fixture(blocks), blocks, tmp_path)
    assert len(pages) >= 3 and all(p.size == (1240, 1754) for p in pages)
    pos = json.loads((tmp_path / "layout.json").read_text())
    assert len(pos) == len(tokens(blocks))
    for i, a in enumerate(pos):
        x, y, r, b = a["box"]
        for other in pos[:i]:
            l, t, u, v = other["box"]
            assert other["page"] != a["page"] or x >= u or r <= l or y >= v or b <= t
    assert (tmp_path / "assignment.pdf").read_bytes().startswith(b"%PDF")


def test_bad_count(tmp_path):
    with pytest.raises(ValueError, match="expects"):
        build_assignment([], BLOCKS, tmp_path)


def test_blank():
    with pytest.raises(ValueError, match="Blank"):
        word_mask(torch.ones(1, 32, 128), 31)


def test_gap():
    im = np.full((30, 90), 255, np.uint8)
    im[5:25, 5:25] = im[5:25, 55:80] = 0
    assert "large internal gap" in quality(im, (0, 0, 90, 30))


def test_right_alignment(tmp_path):
    blocks = [
        dict(kind="row", text="A", amount="1"),
        dict(kind="row", text="B", amount="100"),
    ]
    build_assignment(fixture(blocks), blocks, tmp_path)
    p = json.loads((tmp_path / "layout.json").read_text())
    assert p[1]["box"][2] == p[3]["box"][2] == 1160


def test_tensor(tmp_path):
    t = torch.ones(10, 1, 32, 128)
    t[:, :, 4:24, 6:62] = -1
    assert len(build_assignment(t, [dict(text="x " * 10)], tmp_path)) == 1
