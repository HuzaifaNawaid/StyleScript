from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import pytest
import torch

from data.loader import IAMWordDataset, read_words
from models.generator_s3 import prepare_subset, run_s3
from models.reader import Reader
from tests.test_data import iam_split


@pytest.fixture
def s3_data(iam_split, tmp_path):
    root, split, cfg = iam_split
    train_csv, val_csv = split / "manifest_train.csv", split / "manifest_val.csv"
    train = read_words(train_csv, "train", root, cfg["max_len"])
    val = read_words(val_csv, "val", root, cfg["max_len"])
    excluded = {train[0].word_id: "blank"}
    audit_path = tmp_path / "ink_audit.json"
    audit_counts = {
        "train": {"scanned": len(train), "excluded_by_reason": dict(Counter(excluded.values()))},
        "val": {"scanned": len(val), "excluded_by_reason": {}},
    }
    audit_path.write_text(json.dumps({
        "split_hash": cfg["split_hash"], "root": str(root), "counts": audit_counts,
        "exclusions": {"train": excluded, "val": {}},
    }), encoding="utf-8")
    audit_path.with_name("loader_report.json").write_text(json.dumps({
        "split_hash": cfg["split_hash"], "ink_audit": audit_counts,
        "s1_contract_passed": True, "item_t01_passed": True,
    }), encoding="utf-8")
    return (root, train_csv, val_csv, audit_path, cfg), excluded


def test_s3_subset_is_seeded_distinct_and_uses_fixed_conditioning(s3_data, monkeypatch):
    (root, train_csv, _, _, cfg), excluded = s3_data
    dataset = IAMWordDataset(train_csv, "train", cfg, root=root, invalid_ids=excluded)

    def no_reference_reads(*args):
        pytest.fail("S3 loaded references instead of using the target-only API.")

    monkeypatch.setattr(IAMWordDataset, "__getitem__", no_reference_reads)
    subset = prepare_subset(dataset, cfg, seed=45)
    repeated = prepare_subset(dataset, cfg, seed=45)
    other = prepare_subset(dataset, cfg, seed=46)
    ids = {sample["sample_id"] for sample in subset.samples}
    eligible = {entry.word_id for entry in dataset.targets}
    assert len(ids) == 200 and ids <= eligible and not ids.intersection(excluded)
    assert subset.fingerprint() == repeated.fingerprint()
    assert subset.samples != other.samples
    assert subset.images.shape == (200, 1, 32, 128)
    assert subset.styles.shape == (200, 128)
    assert subset.noise.shape == (200, 10, 8)

    first = subset.samples[0]
    duplicate = next(i for i, sample in enumerate(subset.samples[1:], start=1)
                     if (sample["writer_id"], sample["intended_word"]) == (first["writer_id"], first["intended_word"]))
    other_writer = next(i for i, sample in enumerate(subset.samples) if sample["writer_id"] != first["writer_id"])
    assert torch.equal(subset.ids[0], subset.ids[duplicate])
    assert torch.equal(subset.styles[0], subset.styles[duplicate])
    assert not torch.equal(subset.styles[0], subset.styles[other_writer])
    assert not torch.equal(subset.noise[0][subset.masks[0]], subset.noise[duplicate][subset.masks[duplicate]])


def test_s3_trains_saves_evidence_and_resumes_exactly_on_cpu(s3_data, tmp_path, monkeypatch):
    args, excluded = s3_data
    data_files = args[1:4]
    original_digests = [sha256(path.read_bytes()).digest() for path in data_files]
    locked = args[1].parent / "locked_test" / "manifest_test.csv"
    locked.rename(locked.with_name("not_available.csv"))
    original_open = Path.open

    def reject_test_access(path, *args, **kwargs):
        assert "locked_test" not in path.parts, "S3 opened a locked test path."
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", reject_test_access)
    reader_path = tmp_path / "reader.pt"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(45)
        torch.save({"model": Reader().state_dict()}, reader_path)
    reader_digest = sha256(reader_path.read_bytes()).digest()
    results, checkpoints = tmp_path / "results", tmp_path / "checkpoints"
    options = {"device": "cpu", "batch_size": 32, "preview_every": 2, "reader_checkpoint": reader_path}
    first = run_s3(*args, results, checkpoints, epochs=1, **options)
    before = torch.load(checkpoints / "epoch-00000.pt", weights_only=True)
    after = torch.load(checkpoints / "epoch-00001.pt", weights_only=True)
    assert first["s3_status"] == "pending_visual_review"
    assert first["trainable_parameters"] == 318_145
    assert first["history"][0]["fit_l1"] > first["history"][1]["fit_l1"]
    assert first["history"][-1]["reader"]["samples"] == 200
    assert first["history"][-1]["step"] == 7
    assert after["optimizer"]["state"]
    assert not torch.equal(before["model"]["text_encoder.embedding.weight"],
                           after["model"]["text_encoder.embedding.weight"])
    assert (results / "epoch-00000" / "comparison-10.png").is_file()
    assert (results / "epoch-00001" / "highest-l1.png").is_file()
    assert (results / "epoch-00001" / "lowest-l1.png").is_file()
    assert (results / "epoch-00001" / "visual-review.csv").is_file()
    assert len(list((results / "epoch-00001" / "generated").glob("*.png"))) == 200
    assert (results / "loss.png").is_file()
    subset = json.loads((results / "subset.json").read_text())
    assert not any(sample["sample_id"] in excluded for sample in subset["samples"])

    with pytest.raises(ValueError, match="different run|different subset"):
        run_s3(*args, results, checkpoints, epochs=2, seed=46, **options)

    resumed = run_s3(*args, results, checkpoints, epochs=3, **options)
    assert resumed["completed_epoch"] == 3 and resumed["history"][-1]["step"] == 21
    assert sorted(path.name for path in checkpoints.glob("epoch-*.pt")) == [
        "epoch-00001.pt", "epoch-00002.pt", "epoch-00003.pt",
    ]
    assert (checkpoints / "best-fit.pt").is_file()
    assert (results / "epoch-00002" / "comparison-01.png").is_file()

    uninterrupted_checkpoints = tmp_path / "uninterrupted-checkpoints"
    full = run_s3(*args, tmp_path / "uninterrupted", uninterrupted_checkpoints, epochs=3, **options)
    actual = torch.load(checkpoints / "epoch-00003.pt", weights_only=True)
    expected = torch.load(uninterrupted_checkpoints / "epoch-00003.pt", weights_only=True)
    assert all(torch.equal(tensor, expected["model"][name]) for name, tensor in actual["model"].items())
    assert [row["fit_l1"] for row in resumed["history"]] == [row["fit_l1"] for row in full["history"]]
    assert [sha256(path.read_bytes()).digest() for path in data_files] == original_digests
    assert sha256(reader_path.read_bytes()).digest() == reader_digest


def test_s3_rejects_incompatible_ink_audit(s3_data, tmp_path):
    args, _ = s3_data
    audit_path = args[3]
    audit = json.loads(audit_path.read_text())
    audit["split_hash"] = "wrong split"
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    out_dir = tmp_path / "results"
    with pytest.raises(ValueError, match="matching config"):
        run_s3(*args, out_dir, tmp_path / "checkpoints", epochs=1, device="cpu")
    assert not out_dir.exists()
