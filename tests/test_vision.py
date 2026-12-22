"""Module 4 photo and page tests (T05, T07)."""

import json

import cv2
import numpy as np
import pytest
import torch

from vision.page_builder import PageBuilder, PageLayout, save_png
from vision.word_cutter import WordCutter


def _photo(*, rows=3, ruled=False, angle=0, shade=False):
    photo = np.full((420, 800), 250, dtype=np.uint8)
    for row, text in enumerate(
        ("some words here today", "more words on paper", "write this short note")[:rows]
    ):
        y = 100 + row * 90
        for column, word in enumerate(text.split()):
            cv2.putText(
                photo,
                word,
                (45 + 185 * column, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.45,
                25,
                2,
                cv2.LINE_AA,
            )
        if ruled:
            cv2.line(photo, (8, y + 2), (790, y + 2), 190, 1)
    if shade:
        photo = np.rint(photo * np.linspace(0.68, 1, photo.shape[1])).astype(np.uint8)
    if angle:
        matrix = cv2.getRotationMatrix2D((400, 210), angle, 1)
        photo = cv2.warpAffine(photo, matrix, (800, 420), borderValue=250)
    return photo


@pytest.mark.parametrize(
    ("suffix", "options"),
    [(".png", {}), (".jpeg", {"ruled": True, "angle": -5, "shade": True})],
)
def test_word_cutter_contract(tmp_path, suffix, options):
    path = tmp_path / f"synthetic{suffix}"
    assert cv2.imwrite(str(path), _photo(**options))
    cutter = WordCutter(canvas_h=32, canvas_w=128, num_refs=10)
    crops, preview, report = cutter.cut(path)
    assert crops.shape == (10, 1, 32, 128)
    assert crops.dtype == torch.float32
    assert crops.min() >= -1 and crops.max() == 1 and crops.min() < 0
    assert torch.all(crops[1, ..., -1] == 1)
    assert torch.any((crops > -0.8) & (crops < 0.8))
    assert preview.dtype == np.uint8 and preview.shape[2] == 3
    json.dumps(report)
    assert len({entry["xywh"] for entry in report["selected"]}) == 10
    assert len({entry["line"] for entry in report["selected"]}) == 3
    if options.get("angle"):
        assert report["skew_correction_deg"] == pytest.approx(5, abs=1)


def test_wide_crop_fits_without_stretching():
    cutter = WordCutter(canvas_h=32, canvas_w=128, num_refs=10)
    gray = np.full((60, 240), 255, dtype=np.uint8)
    gray[20:40, 20:220] = 25
    crop = cutter._normalize_crop(gray, (20, 20, 200, 20))
    ys, xs = np.where(crop < 0)
    ink_height = ys.max() - ys.min() + 1
    ink_width = xs.max() - xs.min() + 1
    assert ink_width / ink_height == pytest.approx(10, abs=1)
    assert np.all(crop[0] == 1) and np.all(crop[-1] == 1)


def test_word_cutter_errors(tmp_path):
    path = tmp_path / "photo.png"
    cutter = WordCutter(canvas_h=32, canvas_w=128, num_refs=10)
    with pytest.raises(ValueError, match="Could not read"):
        cutter.cut(path)
    path.write_bytes(b"invalid image")
    with pytest.raises(ValueError, match="Choose a readable PNG or JPEG"):
        cutter.cut(path)
    assert cv2.imwrite(str(path), _photo(rows=1))
    with pytest.raises(ValueError, match=r"Found \d usable word crops. Need 10"):
        cutter.cut(path)


def _word(width, ink=-0.95):
    word = np.ones((1, 32, 128), dtype=np.float32)
    word[0, 7:25, :width] = ink
    return word


def test_page_trim_wrap_and_newlines(tmp_path):
    layout = PageLayout(
        height=145,
        width=100,
        margin=10,
        line_height=30,
        word_scale=1,
        word_gap=5,
        baseline_jitter=0,
        size_jitter=0,
        spacing_jitter=0,
        rotation_deg=0,
    )
    builder = PageBuilder(canvas_h=32, canvas_w=128, layout=layout)
    words = [_word(25), _word(25, -0.5), _word(35), _word(25)]
    page = builder.build(words, [0, 0, 0, 1, 0], seed=7)
    assert page.shape == (145, 100) and page.dtype == np.uint8
    assert np.all(page[:, :10] == 255) and np.all(page[:, 90:] == 255)
    assert np.all(page[:10] == 255) and np.all(page[135:] == 255)
    assert np.any(page[10:40, 10:35] < 30)
    assert np.any((page[10:40, 41:66] > 50) & (page[10:40, 41:66] < 100))
    assert np.any(page[40:70, 10:45] < 30)
    assert np.any(page[70:100, 10:35] < 30)
    assert np.all(page[100:] == 255)
    path = tmp_path / "page.png"
    save_png(page, path)
    assert np.array_equal(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), page)


def test_page_seed_and_invalid_input():
    builder = PageBuilder(canvas_h=32, canvas_w=128, layout=PageLayout())
    words = [torch.from_numpy(_word(40)) for _ in range(5)]
    breaks = [0, 0, 2, 0, 0, 0]
    page = builder.build(words, breaks, seed=7)
    assert page.shape == (1754, 1240)
    assert np.array_equal(page, builder.build(words, breaks, seed=7))
    assert not np.array_equal(page, builder.build(words, breaks, seed=8))
    assert np.all(page[196:292] == 255)
    with pytest.raises(ValueError, match="newline counts"):
        builder.build(words, [0], seed=7)
    with pytest.raises(ValueError, match="no visible ink"):
        builder.build([_word(0)], [0, 0], seed=7)
    with pytest.raises(ValueError, match="float32"):
        builder.build([np.ones((32, 128), np.float32)], [0, 0], seed=7)
    with pytest.raises(ValueError, match="too long"):
        builder.build(words, [0, 20, 0, 0, 0, 0], seed=7)
