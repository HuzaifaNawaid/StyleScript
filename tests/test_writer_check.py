import json
from pathlib import Path

from PIL import Image, ImageDraw
import pytest
import torch

from data.build_manifest import MANIFEST_COLUMNS, write_csv
from data.loader import load_config
from data.split_manifest import build_splits
from models.writer_check import (
    WriterCheck, check_frozen_gradient, load_frozen_writer_check, prepare_data, run_s4,
    train_writer_check, writer_holdout, writer_loss, WriterWord,
)


def draw_word(writer, number):
    image = Image.new("L", (90, 34), 255)
    draw = ImageDraw.Draw(image)
    width, slant = 1 + writer % 4, (writer % 5) * 3 - 6
    for stroke in range(2 + writer % 3):
        left = 6 + stroke * 22 + number % 4
        draw.line((left, 28, left + slant + 10, 6), fill=20 * (writer % 3), width=width)
    draw.ellipse((60 + number % 3, 10, 72 + writer % 6, 26), outline=0, width=width)
    return image


@pytest.fixture
def writer_split(tmp_path):
    cfg = {**load_config(Path(__file__).resolve().parents[1] / "config.yaml"), "split_hash": None}
    root = tmp_path / "iam"
    root.mkdir()
    rows = []
    for writer in range(10):
        forms = [f"a01-{writer:03d}u"] if writer % 2 else [f"a01-{writer:03d}u", f"b02-{writer:03d}"]
        for number in range(32):
            form = forms[0] if number < 26 or len(forms) == 1 else forms[1]
            word_id = f"{form}-00-{number:02d}"
            label = "word" if number < 24 else "Ref."
            draw_word(writer, number).save(root / f"{word_id}.png")
            rows.append((word_id, f"{word_id}.png", form, str(writer), label, len(label),
                         str(number < 24).lower(), ""))
    rows.sort()
    master = tmp_path / "master.csv"
    write_csv(master, MANIFEST_COLUMNS, rows)
    split = tmp_path / "splits"
    cfg["split_hash"] = build_splits(root, master, split, cfg)["split_hash"]
    t5 = tmp_path / "t5"
    t5.mkdir()
    counts = {"train": {"scanned": 0, "excluded_by_reason": {}}, "val": {"scanned": 0, "excluded_by_reason": {}}}
    (t5 / "ink_audit.json").write_text(json.dumps({
        "split_hash": cfg["split_hash"], "root": str(root.resolve()), "counts": counts,
        "exclusions": {"train": {}, "val": {}},
    }), encoding="utf-8")
    (t5 / "loader_report.json").write_text(json.dumps({
        "split_hash": cfg["split_hash"], "ink_audit": counts, "s1_contract_passed": True, "item_t01_passed": True,
    }), encoding="utf-8")
    return root, split / "manifest_train.csv", cfg, t5


def small_cfg(cfg, **changes):
    return {**cfg, "writer_s4_writers": 3, "writer_s4_words_per_writer": 6, "writer_s4_batch_size": 18,
            "writer_s4_lr": 0.003, "writer_s4_max_epochs": 80, "writer_s4_acc_target": 1.0,
            "writer_train_batch_size": 16, "writer_train_words_per_writer_epoch": 8, "writer_train_lr": 0.003,
            **changes}


def test_shapes_loss_and_label_checks():
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    torch.manual_seed(0)
    model = WriterCheck(cfg, 5)
    images = torch.rand(4, 1, 32, 128).mul(2).sub(1)
    labels = torch.tensor([0, 1, 4, 2])
    assert model(images).shape == (4, 5)
    assert torch.isfinite(model.writer_loss(images, labels))
    kinds = {type(module).__name__ for module in model.modules()}
    assert "GroupNorm" in kinds and "BatchNorm2d" not in kinds
    with pytest.raises(ValueError, match="training-writer indices"):
        model.writer_loss(images, torch.tensor([0, 1, 5, 2]))
    with pytest.raises(ValueError, match="IAM validation and test have none"):
        model.writer_loss(images, None)
    with pytest.raises(ValueError, match="WriterCheck expects"):
        model(torch.zeros(4, 32, 128))


def test_frozen_checkpoint_passes_gradient_to_image_only(tmp_path):
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    index = {"000": 0, "001": 1, "002": 2}
    torch.manual_seed(0)
    model = WriterCheck(cfg, 3)
    checkpoint = tmp_path / "best.pt"
    torch.save({"model": model.state_dict(), "writer_index": index,
                "body_config": {"style_groupnorm_groups": 8, "style_leaky_slope": 0.2}}, checkpoint)
    (tmp_path / "training_writer_index.json").write_text(json.dumps(index), encoding="utf-8")
    frozen = load_frozen_writer_check(checkpoint, bind_loss=False)
    images = torch.rand(4, 1, 32, 128).mul(2).sub(1)
    labels = torch.tensor([0, 1, 2, 0])
    result = check_frozen_gradient(frozen, images, labels)
    assert result["passed"] and result["writer_check_frozen"] and result["input_gradient_norm"] > 0
    images.requires_grad_()
    writer_loss(images, labels, writer_check=frozen).backward()
    assert images.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in frozen.parameters())

    (tmp_path / "training_writer_index.json").write_text(json.dumps({"000": 0, "001": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the writer mapping"):
        load_frozen_writer_check(checkpoint, bind_loss=False)
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        load_frozen_writer_check(tmp_path / "missing.pt")


def test_holdout_is_forms_first_deterministic_and_keeps_fit_classes():
    words = [WriterWord(f"a01-001u-00-{n:02d}", Path("x"), "1", "a01-001u") for n in range(30)]
    words += [WriterWord(f"a01-002u-00-{n:02d}", Path("x"), "2", "a01-002u") for n in range(18)]
    words += [WriterWord(f"b01-002-00-{n:02d}", Path("x"), "2", "b01-002") for n in range(3)]
    held = writer_holdout(words, 46, 0.1)
    assert held == writer_holdout(words, 46, 0.1)
    assert held["1"]["by"] == "word" and len(held["1"]["word_ids"]) == 3
    assert held["2"] == {"by": "form", "forms": ["b01-002"], "word_ids": [f"b01-002-00-{n:02d}" for n in range(3)]}
    assert writer_holdout(words, 47, 0.1)["1"] != held["1"]
    single = [WriterWord("a01-003u-00-00", Path("x"), "3", "a01-003u")]
    assert writer_holdout(single, 46, 0.1)["3"]["word_ids"] == []


def test_prepare_data_uses_training_index_and_no_validation_writers(writer_split):
    root, manifest, cfg, t5 = writer_split
    _, _, _, index, words, held = prepare_data(root, manifest, cfg, t5)
    assert index == json.loads(manifest.with_name("training_writer_index.json").read_text(encoding="utf-8"))
    assert {word.writer for word in words} == set(index) == set(held)
    assert all(entry["word_ids"] for entry in held.values())
    multi_form = {word.writer for word in words if word.form.startswith("b02")}
    assert multi_form and all(held[writer]["by"] == "form" for writer in multi_form)
    _, _, _, _, _, disabled = prepare_data(root, manifest, {**cfg, "writer_holdout_enabled": False}, t5)
    assert disabled == {}


def test_s4_overfits_a_few_writers(writer_split, tmp_path):
    root, manifest, cfg, t5 = writer_split
    report = run_s4(root, manifest, small_cfg(cfg), t5, tmp_path / "s4", device="cpu")
    assert report["s4_passed"] and report["fit_accuracy"] == 1.0
    assert report["t03_gradient_passed"]
    held = prepare_data(root, manifest, cfg, t5)[5]
    held_ids = {word_id for entry in held.values() for word_id in entry["word_ids"]}
    assert held_ids.isdisjoint(report["word_ids"])
    assert (tmp_path / "s4" / "training_writer_index.json").is_file()


def test_full_training_reports_holdout_top1_and_resumes(writer_split, tmp_path):
    root, manifest, cfg, t5 = writer_split
    cfg = small_cfg(cfg)
    out = tmp_path / "drive"
    first = train_writer_check(root, manifest, cfg, t5, out, epochs=1, workers=0, device="cpu")
    assert first["epochs_completed"] == 1 and first["resume_events"] == []
    report = train_writer_check(root, manifest, cfg, t5, out, epochs=2, workers=0, device="cpu")
    assert report["epochs_completed"] == 2
    assert report["resume_events"] == [{"from_epoch": 1, "from_step": first["history"][0]["step"]}]
    assert report["classes"] == 8 and report["chance_top1"] == pytest.approx(1 / 8)
    assert report["measured_classes"] == 8 and report["holdout_samples"] > 0
    assert 0 <= report["best_holdout_top1"] <= 1 and isinstance(report["top1_passed"], bool)
    assert report["t03_gradient_passed"]
    saved = json.loads((out / "writer_check_report.json").read_text(encoding="utf-8"))
    assert saved["checkpoint_sha256"] == report["checkpoint_sha256"]
    for name in ("best.pt", "training_writer_index.json", "writer_holdout.json"):
        assert (out / name).is_file()
    load_frozen_writer_check(out / "best.pt", bind_loss=False)
    with pytest.raises(ValueError, match="other data or settings"):
        train_writer_check(root, manifest, {**cfg, "writer_train_lr": 0.01}, t5, out, epochs=3, workers=0,
                           device="cpu")
