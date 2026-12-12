from hashlib import sha256
from io import BytesIO
from pathlib import Path

from matplotlib import get_data_path
from PIL import Image
import pytest
import torch

from baseline import render_font
from data.loader import load_config
from data.preprocess import to_grayscale


@pytest.fixture
def font_path():
    return Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"


def test_seeded_word_fits_shared_canvas(font_path):
    word = render_font.render_word("hand", font_path, 43)
    assert word.shape == (1, 32, 128) and word.dtype == torch.float32
    assert -1 <= word.min() < 0 and word.max() == 1
    assert torch.equal(word, render_font.render_word("hand", font_path, 43))
    assert not torch.equal(word, render_font.render_word("hand", font_path, 44))
    with pytest.raises(ValueError, match="one nonempty token"):
        render_font.render_word("two words", font_path, 43)


def test_sample_sheet_exports_matching_word_and_line_images(font_path, tmp_path):
    fonts = tmp_path / "fonts"
    fonts.mkdir()
    font = fonts / font_path.name
    font.write_bytes(font_path.read_bytes())
    cfg = load_config()
    out = tmp_path / "rendered"
    report = render_font.make_sample_sheet(fonts, ["written by hand"], 43, out, cfg)
    sample, = report["samples"]
    assert [word["text"] for word in sample["words"]] == ["written", "by", "hand"]
    assert report["canvas"] == [32, 128]
    assert (out / report["sample_sheet"]).is_file()
    replayed_line = render_font.render_line(sample["text"], font, sample["line_seed"])
    with Image.open(out / sample["line_file"]) as line:
        assert line.height == 32 and line.tobytes() == replayed_line.tobytes()
    for word in sample["words"]:
        replay = render_font.render_word(word["text"], font, word["seed"])
        with Image.open(out / word["file"]) as image:
            assert image.size == (128, 32) and image.tobytes() == to_grayscale(replay).tobytes()
        assert (replay[..., word["fitted_width"]:] == 1).all()


def test_default_font_and_license_cache(font_path, tmp_path, monkeypatch):
    calls = []
    font_bytes = font_path.read_bytes()
    license_bytes = b"SIL OPEN FONT LICENSE Version 1.1"

    def download(url, *, timeout):
        calls.append(url)
        return BytesIO(license_bytes if url.endswith("/OFL.txt") else font_bytes)

    monkeypatch.setattr(render_font, "urlopen", download)
    first = render_font.download_default_fonts(tmp_path)
    assert len(calls) == 6
    assert {item["family"] for item in first} == {"Caveat", "Kalam", "Patrick Hand"}
    for item in first:
        assert item["font_sha256"] == sha256(font_bytes).hexdigest()
        assert (tmp_path / item["license_file"]).read_bytes() == license_bytes
    assert render_font.download_default_fonts(tmp_path) == first
    assert len(calls) == 6
