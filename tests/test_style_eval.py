from pathlib import Path
import random

from PIL import Image, ImageDraw
import pytest
import torch

from data.loader import load_config
from data.preprocess import preprocess_word
import evaluation.style as style_module
from evaluation.style import split_half_baseline, style_similarity, word_features, writer_descriptor


@pytest.fixture
def cfg():
    return load_config(Path(__file__).resolve().parents[1] / "config.yaml")


def writer_words(width, slant, count, seed, cfg):
    rng = random.Random(seed)
    images = []
    for _ in range(count):
        image = Image.new("L", (110, 36), 255)
        draw = ImageDraw.Draw(image)
        for stroke in range(rng.randint(3, 5)):
            x = 6 + stroke * 18 + rng.randint(0, 3)
            draw.line((x, 30, x + slant, 6), fill=0, width=width)
        images.append(preprocess_word(image, cfg)[0])
    return torch.stack(images)


def test_features_are_finite_and_sensitive_to_width_and_slant(cfg):
    thin_right = writer_words(1, 10, 1, 0, cfg)[0]
    thick_left = writer_words(5, -10, 1, 0, cfg)[0]
    first, second = word_features(thin_right, cfg), word_features(thick_left, cfg)
    assert first.shape == second.shape and torch.isfinite(first).all()
    assert torch.equal(first, word_features(thin_right, cfg))
    assert second[0] > first[0]
    assert first[2] * second[2] < 0
    with pytest.raises(ValueError, match="no ink"):
        word_features(torch.ones(1, 32, 128), cfg)
    with pytest.raises(ValueError, match="float32 word images"):
        word_features(torch.ones(32, 128), cfg)


def test_matching_generated_writers_score_above_chance(cfg):
    styles = {"w1": (1, 12), "w2": (4, -8), "w3": (2, 0), "w4": (5, 14)}
    real = {name: writer_words(width, slant, 6, 1, cfg) for name, (width, slant) in styles.items()}
    generated = {name: writer_words(width, slant, 6, 2, cfg) for name, (width, slant) in styles.items()}
    result = style_similarity(real, generated, cfg)
    assert result["generated_vs_real"]["trials"] == 12
    assert result["generated_vs_real"]["percent"] == 100.0
    assert result["real_split_half_baseline"]["percent"] == 100.0
    swapped = dict(zip(generated, reversed(list(generated.values()))))
    assert style_similarity(real, swapped, cfg)["generated_vs_real"]["percent"] < 50


def test_identical_writers_do_not_score(cfg):
    same = writer_words(3, 5, 4, 3, cfg)
    result = split_half_baseline({"a": same, "b": same}, cfg)
    assert result["percent"] == 0.0 and result["chance_percent"] == 50.0
    assert writer_descriptor(same, cfg).shape == word_features(same[0], cfg).shape


def test_measure_is_independent_of_trained_networks():
    source = Path(style_module.__file__).read_text(encoding="utf-8")
    assert "writer_check" not in source and "style_encoder" not in source and "models" not in source
