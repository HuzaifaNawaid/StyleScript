import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch
import yaml

import infer
from data.loader import load_config
from models.style_encoder import StyleEncoder
from models.generator import Generator


PROJECT = Path(__file__).resolve().parents[1]


class FakeCutter:
    def __init__(self, crops=None, error=None):
        self.crops, self.error = crops, error

    def cut(self, path):
        if self.error:
            raise ValueError(self.error)
        if self.crops is not None:
            return self.crops, None, {"num_candidates": 0}
        crops = torch.rand(10, 1, 32, 128, generator=torch.Generator().manual_seed(7)).mul(2).sub(1)
        return crops, np.zeros((4, 4, 3), np.uint8), {"num_candidates": 14}


class FakePageBuilder:
    def __init__(self):
        self.calls = []

    def build(self, word_images, breaks, seed):
        self.calls.append((len(word_images), list(breaks), seed))
        strip = np.concatenate([image[0].numpy() for image in word_images], axis=1)
        return np.rint((strip + 1) * 127.5).astype(np.uint8)


@pytest.fixture
def cfg():
    return load_config(PROJECT / "config.yaml")


@pytest.fixture
def ckpt(cfg, tmp_path):
    folder = tmp_path / "ckpt"
    folder.mkdir()
    torch.manual_seed(0)
    cfg = {**cfg, "spatial_conditioning": "global-residual"}
    torch.save({"style_encoder": StyleEncoder(cfg).state_dict(), "generator": Generator(cfg).state_dict()},
               folder / cfg["infer_checkpoint_name"])
    (folder / "stylescript_infer.yaml").write_text(yaml.safe_dump(cfg))
    return folder


def run(cfg, ckpt, out, text="hello world\n\nfoo", seed=5, **overrides):
    options = {"cutter": FakeCutter(), "page_builder": FakePageBuilder(), "consent": "flag"}
    options.update(overrides)
    return infer.run("photo.png", text, out, seed, ckpt, cfg, **options)


def test_page_and_run_record(cfg, ckpt, tmp_path):
    builder = FakePageBuilder()
    record = run(cfg, ckpt, tmp_path / "out" / "page.png", page_builder=builder)
    assert builder.calls == [(3, [0, 0, 2, 0], 5)]
    assert (tmp_path / "out" / "page.png").is_file()
    saved = json.loads((tmp_path / "out" / "page.run.json").read_text(encoding="utf-8"))
    assert saved == record
    assert record["seed"] == 5 and len(set(record["word_seeds"])) == 3
    assert record["checkpoint"]["file"] == cfg["infer_checkpoint_name"] and len(record["checkpoint"]["sha256"]) == 64
    assert record["generator"] == "global-residual" and record["consent"] == "flag"
    assert "photo" not in json.dumps(record)


def test_same_seed_same_page_and_new_seed_new_noise(cfg, ckpt, tmp_path):
    run(cfg, ckpt, tmp_path / "a.png", seed=11)
    run(cfg, ckpt, tmp_path / "b.png", seed=11)
    run(cfg, ckpt, tmp_path / "c.png", seed=12)
    assert (tmp_path / "a.png").read_bytes() == (tmp_path / "b.png").read_bytes()
    first = json.loads((tmp_path / "a.run.json").read_text(encoding="utf-8"))["word_seeds"]
    other = json.loads((tmp_path / "c.run.json").read_text(encoding="utf-8"))["word_seeds"]
    assert first != other


def test_words_and_breaks_keep_order_and_newlines():
    assert infer.words_and_breaks([["a", "b"], [], ["c"]]) == (["a", "b", "c"], [0, 0, 2, 0])
    assert infer.words_and_breaks([[], ["a"], []]) == (["a"], [1, 1])


def test_style_encoder_is_eval_and_weights_do_not_change(cfg, ckpt, monkeypatch):
    encoder, generator, checkpoint = infer.load_pipeline_checkpoint(ckpt, cfg, "cpu")
    assert not encoder.training and not any(parameter.requires_grad for parameter in encoder.parameters())
    before = {name: value.clone() for name, value in encoder.state_dict().items()}
    monkeypatch.setattr(infer, "load_pipeline_checkpoint", lambda *args: (encoder, generator, checkpoint))
    calls = []
    original = encoder.forward
    monkeypatch.setattr(encoder, "forward", lambda refs: calls.append(refs.shape) or original(refs))
    run(cfg, ckpt, Path(ckpt) / "page.png")
    assert calls == [(1, 10, 1, 32, 128)]
    assert all(torch.equal(before[name], value) for name, value in encoder.state_dict().items())


@pytest.mark.parametrize("text, message", [
    ("", "empty"), ("Hello", "'Hello'"), ("hi there!", "'there!'"), ("abcdefghijk", "Maximum length"),
])
def test_invalid_text_is_rejected_with_the_word(cfg, ckpt, tmp_path, text, message):
    with pytest.raises(infer.PipelineError, match=message):
        run(cfg, ckpt, tmp_path / "page.png", text=text)
    assert not (tmp_path / "page.png").exists()


def test_fr08_errors(cfg, ckpt, tmp_path, monkeypatch):
    out = tmp_path / "page.png"
    with pytest.raises(infer.PipelineError, match="Checkpoint not found"):
        run(cfg, tmp_path / "nowhere", out)
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / cfg["infer_checkpoint_name"]).write_bytes(b"not a checkpoint")
    with pytest.raises(infer.PipelineError, match="unreadable"):
        run(cfg, tmp_path / "bad", out)
    with pytest.raises(infer.PipelineError, match="Segmentation failed: Found 4 usable"):
        run(cfg, ckpt, out, cutter=FakeCutter(error="Found 4 usable word crops."))
    with pytest.raises(infer.PipelineError, match="Wrong tensor shape for reference crops"):
        run(cfg, ckpt, out, cutter=FakeCutter(crops=torch.zeros(9, 1, 32, 128)))
    monkeypatch.setattr(Generator, "generate_word", lambda self, text, style, seed: torch.zeros(1, 32, 64))
    with pytest.raises(infer.PipelineError, match="Wrong tensor shape for generated word"):
        run(cfg, ckpt, out)
    monkeypatch.setattr(Generator, "generate_word", lambda self, text, style, seed: 1 / 0)
    with pytest.raises(infer.PipelineError, match="Inference failed on word 'hello'"):
        run(cfg, ckpt, out)
    with pytest.raises(infer.PipelineError, match=".png"):
        run(cfg, ckpt, tmp_path / "page.jpg")
    assert not out.exists()


def test_consent_is_required(capsys):
    with pytest.raises(infer.PipelineError, match="Consent was not confirmed"):
        infer.confirm_consent(False, ask=lambda prompt: "no")
    assert infer.confirm_consent(False, ask=lambda prompt: " YES ") == "prompt"
    assert infer.confirm_consent(True) == "flag"
    assert "permission" in capsys.readouterr().out


def test_cli_text_and_text_file_give_the_same_page(cfg, ckpt, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(infer, "build_components", lambda cfg: (FakeCutter(), FakePageBuilder()))
    text_file = tmp_path / "text.txt"
    text_file.write_text("hello world\nfoo", encoding="utf-8")
    common = ["--reference", "photo.png", "--seed", "3", "--ckpt", str(ckpt), "--config", str(PROJECT / "config.yaml")]
    assert infer.main([*common, "--text", "hello world\nfoo", "--out", str(tmp_path / "a.png")], ask=lambda p: "yes") == 0
    assert infer.main([*common, "--text-file", str(text_file), "--out", str(tmp_path / "b.png")], ask=lambda p: "yes") == 0
    assert (tmp_path / "a.png").read_bytes() == (tmp_path / "b.png").read_bytes()
    assert infer.main([*common, "--text", "hi", "--out", str(tmp_path / "c.png")], ask=lambda p: "no") == 2
    assert not (tmp_path / "c.png").exists()
    assert infer.main([*common, "--text", "hi", "--out", str(tmp_path / "d.png"), "--ckpt", str(tmp_path)],
                      ask=lambda p: "yes") == 2
    assert "Error: Checkpoint not found" in capsys.readouterr().err


def test_end_to_end_with_jalal_word_cutter_and_page_builder(cfg, ckpt, tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("vision.word_cutter", reason="Jalal's vision/ is not on this branch yet.")
    photo = Image.new("L", (1200, 700), 245)
    draw = ImageDraw.Draw(photo)
    for row in range(4):
        for column in range(5):
            left, top = 60 + column * 220, 80 + row * 140
            for stroke in range(4):
                x = left + stroke * 28
                draw.line((x, top + 50, x + 14, top), fill=30, width=5)
                draw.arc((x - 6, top + 10, x + 22, top + 52), 0, 300, fill=30, width=5)
    photo.save(tmp_path / "photo.png")
    cutter, builder = infer.build_components(cfg)
    record = infer.run(tmp_path / "photo.png", "the quick\nfox", tmp_path / "page.png", 9, ckpt, cfg,
                       cutter=cutter, page_builder=builder, consent="flag")
    page = np.array(Image.open(tmp_path / "page.png"))
    # The random Generator fixture exercises actual compositing, without a trained ink contrast target.
    assert page.dtype == np.uint8 and page.ndim == 2 and (page < 255).any()
    assert record["words"] == 3 and record["crops_found"] >= 10
