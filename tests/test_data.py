from collections import Counter
from pathlib import Path
import random

from PIL import Image, ImageDraw
import pytest
import torch

from data.build_manifest import MANIFEST_COLUMNS, write_csv
from data.loader import IAMWordDataset, WriterEpochSampler, collate_words, load_config
from data.preprocess import BlankWord, preprocess_word
from data.smoke_loader import development_split, smoke_loader
from data.split_manifest import build_splits


@pytest.fixture
def iam_split(tmp_path):
    project = Path(__file__).resolve().parents[1]
    cfg = {**load_config(project / "config.yaml"), "split_hash": None, "targets_per_writer_epoch": 4, "batch_size": 4}
    root = tmp_path / "iam"
    root.mkdir()
    rows = []
    labels = ["abcdefgh"] * 20 + ["ink"] * 12 + ["Mr.", "word!", "abcdefghijk"]
    for writer in range(10):
        form = f"a01-{writer:03d}u"
        for number, label in enumerate(labels):
            word_id = f"{form}-00-{number:02d}"
            filename = f"{word_id}.png"
            image = Image.new("L", (80, 30), 255)
            ImageDraw.Draw(image).text((5, 5), label, fill=0)
            image.save(root / filename)
            rows.append((word_id, filename, form, str(writer), label, len(label),
                         str(number < 32).lower(), ""))
    master = tmp_path / "master.csv"
    write_csv(master, MANIFEST_COLUMNS, rows)
    split = tmp_path / "splits"
    cfg["split_hash"] = build_splits(root, master, split, cfg)["split_hash"]
    return root, split, cfg


def test_geometry_preserves_proportions_padding_and_width_metadata():
    image = Image.new("L", (220, 70), 255)
    ImageDraw.Draw(image).rectangle((20, 20, 199, 33), fill=0)
    cfg = {"canvas_h": 32, "canvas_w": 128, "ink_margin": 2}
    tensor, geometry = preprocess_word(image, cfg)
    assert geometry.source_width == 220 and geometry.fitted_width == 128
    assert tensor.shape == (1, 32, 128) and tensor.dtype == torch.float32
    assert tensor.min() == -1 and tensor.max() == 1
    assert (tensor[:, :9, :] == 1).all() and (tensor[:, -10:, :] == 1).all()
    narrow = image.crop((10, 10, 40, 45))
    tensor, geometry = preprocess_word(narrow, cfg)
    assert geometry.fitted_width < 128
    assert (tensor[:, :, geometry.fitted_width:] == 1).all()
    first_ink_column = (tensor[0] < 0).any(dim=0).nonzero()[0].item()
    assert 2 <= first_ink_column <= 5  # Scaled two-pixel crop margin at the left edge.
    with pytest.raises(BlankWord):
        preprocess_word(Image.new("L", (16, 12), 255), cfg)


def test_seeded_training_augmentation_changes_ink_reproducibly():
    cfg = {"canvas_h": 32, "canvas_w": 128, "ink_margin": 2}
    image = Image.new("L", (60, 22), 255)
    ImageDraw.Draw(image).line((3, 17, 55, 5), fill=52, width=4)
    base, _ = preprocess_word(image, cfg)
    first, _ = preprocess_word(image, cfg, rng=random.Random(42))
    repeat, _ = preprocess_word(image, cfg, rng=random.Random(42))
    assert torch.equal(first, repeat)
    assert not torch.equal(first, base)
    assert first.shape == base.shape and -1 <= first.min() <= first.max() <= 1


def test_dataset_keeps_reference_only_labels_and_writer_boundaries(iam_split):
    root, split, cfg = iam_split
    train = IAMWordDataset(split / "manifest_train.csv", "train", cfg, train=True, root=root)
    val = IAMWordDataset(split / "manifest_val.csv", "val", cfg, root=root)
    assert train.writers.isdisjoint(val.writers)
    refs, target, ids, length, mask, writer, (target_id, ref_ids) = train[(0, 2)]
    assert refs.shape == (10, 1, 32, 128) and target.shape == (1, 32, 128)
    assert refs.dtype == target.dtype == torch.float32
    assert -1 <= refs.min() <= refs.max() <= 1 and -1 <= target.min() <= target.max() <= 1
    assert ids.shape == mask.shape == (10,) and ids.dtype == torch.long and mask.dtype == torch.bool
    assert length == 8 and ids.tolist() == list(range(1, 9)) + [0, 0]
    assert mask.tolist() == [True] * 8 + [False] * 2
    assert writer == train.writer_indices[train.targets[0].writer]
    assert len(ref_ids) == len(set(ref_ids)) == 10 and target_id not in ref_ids
    ref_group = {word.word_id: word for word in train.references[train.targets[0].writer]}
    assert all(ref_group[ref_id].writer == train.targets[0].writer for ref_id in ref_ids)
    assert {"Mr.", "word!", "abcdefghijk"}.issubset(word.text for word in ref_group.values())
    assert {word.text for word in train.targets} == {"ink", "abcdefgh"}
    assert torch.equal(refs, train[(0, 2)][0])
    assert torch.equal(val[(0, 4)][0], val[(0, 5)][0])
    _, _, _, lengths, _, writers, samples = collate_words([val[0], val[1]])
    assert writers is None and lengths.dtype == torch.long and samples[0] == val[0][-1]

    sampler = WriterEpochSampler(train, cap=3, seed=42)
    batch = list(sampler)
    assert len({index for index, _ in batch}) == len(batch)
    assert set(Counter(train.targets[index].writer for index, _ in batch).values()) == {3}
    sampler.set_epoch(1)
    assert list(sampler) != batch


def test_s1_records_exclusions_and_uses_only_unlocked_files(iam_split, tmp_path):
    root, split, cfg = iam_split
    train, val = split / "manifest_train.csv", split / "manifest_val.csv"
    test_manifest = split / "locked_test" / "manifest_test.csv"
    val_writer_labels = IAMWordDataset(
        test_manifest, "test", cfg, root=root, test_lock=split / "test_manifest_lock.json",
    )
    assert val_writer_labels[0][5] is None
    with pytest.raises(ValueError, match="authorized P5"):
        IAMWordDataset(test_manifest, "test", cfg, root=root)
    test_manifest.rename(test_manifest.with_name("unavailable_during_s1.csv"))
    blank, unreadable = IAMWordDataset(train, "train", cfg, root=root).targets[:2]
    Image.new("L", (56, 24), 255).save(blank.path)
    unreadable.path.write_bytes(b"not a png")
    out = tmp_path / "s1"
    report = smoke_loader(root, train, val, cfg, out, workers=0, batches=2)
    assert report["s1_contract_passed"] and report["item_t01_passed"]
    assert report["ink_audit"]["train"]["excluded_by_reason"] == {"blank": 1, "unreadable": 1}
    assert report["preview_count"] == 32 and report["long_words_to_review"] == 20
    assert report["timed_samples"] > 0
    assert all((out / name).is_file() for name in ("ink_audit.json", "loader_report.json",
                                                   "s1_preview.png", "long_words_preview.png"))


def test_modified_csv_cannot_be_used_for_s1(iam_split):
    _, split, cfg = iam_split
    train, val = split / "manifest_train.csv", split / "manifest_val.csv"
    val.write_bytes(val.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="val CSV differs"):
        development_split(train, val, cfg)
