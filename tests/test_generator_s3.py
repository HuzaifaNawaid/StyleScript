from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import pytest
import torch

from data.loader import IAMWordDataset, read_words
from models.generator_s3 import _balanced_l1, _image_metrics, diagnostic_paths, prepare_subset, run_s3, run_s3_diagnostic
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


def test_diagnostic_balances_region_errors_and_measures_saturation():
    targets = torch.tensor([[[[-1.0, 1.0, 1.0, 1.0]]]])
    images = torch.tensor([[[[1.0, -1.0, 1.0, 0.5]]]], requires_grad=True)
    diagnostic = {"ink_threshold": 0.5, "saturation_threshold": 0.99}
    metrics = _image_metrics(images, targets, diagnostic)
    assert metrics == pytest.approx({
        "l1": 1.125, "foreground_l1": 2.0, "background_l1": 2.5 / 3,
        "target_ink_fraction": 0.25, "generated_ink_fraction": 0.5,
        "white_saturation_fraction": 0.5, "dark_saturation_fraction": 0.25,
    })
    loss = _balanced_l1(images, targets, 0.5)
    assert loss.item() == pytest.approx((2 + 2.5 / 3) / 2)
    loss.backward()
    torch.testing.assert_close(images.grad, torch.tensor([[[[0.5, -1 / 6, 0.0, -1 / 6]]]]))

    background_only = torch.ones_like(targets)
    assert _balanced_l1(images, background_only, 0.5).item() == pytest.approx(0.625)
    assert _image_metrics(images, background_only, diagnostic)["foreground_l1"] is None


def test_diagnostic_uses_fixed_16_and_excludes_audited_targets(s3_data):
    (root, train_csv, _, _, cfg), excluded = s3_data
    dataset = IAMWordDataset(train_csv, "train", cfg, root=root, invalid_ids=excluded)
    count = cfg["s3_diagnostic"]["sample_count"]
    seed = cfg["s3_diagnostic"]["seed"]
    first = prepare_subset(dataset, cfg, seed, sample_count=count)
    repeated = prepare_subset(dataset, cfg, seed, sample_count=count)
    assert len({sample["sample_id"] for sample in first.samples}) == 16
    assert not any(sample["sample_id"] in excluded for sample in first.samples)
    assert first.fingerprint() == repeated.fingerprint()
    assert first.fingerprint() != replace(first, noise=first.noise.roll(1, dims=0)).fingerprint()


def test_diagnostic_runs_are_isolated_fresh_and_resumable(s3_data, tmp_path, monkeypatch):
    (root, train_csv, val_csv, audit, cfg), _ = s3_data
    cfg = {**cfg, "s3_diagnostic": {**cfg["s3_diagnostic"], "epochs": 1, "preview_steps": [1, 3]}}
    writable = tmp_path / "StyleScript_Module2"
    args = root, train_csv, val_csv, audit, cfg, writable
    options = {"run_name": "seed45", "device": "cpu"}
    preserved = (
        writable / "outputs/m2-t3-s3/seed45/s3_report.json",
        writable / "checkpoints/m2-t3-s3/seed45/epoch-00050.pt",
    )
    for path in preserved:
        path.parent.mkdir(parents=True)
        path.write_bytes(b"original seed45 evidence")

    original_open = Path.open

    def reject_locked_read(path, *args, **kwargs):
        assert "locked_test" not in path.parts
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", reject_locked_read)
    plain = run_s3_diagnostic(*args, **options)
    balanced = run_s3_diagnostic(*args, loss_mode="balanced-l1", **options)
    plain_dir, plain_ckpt = diagnostic_paths(writable, "seed45", "plain-l1")
    balanced_dir, balanced_ckpt = diagnostic_paths(writable, "seed45", "balanced-l1")
    assert plain["s3_status"] == balanced["s3_status"] == "diagnostic_only"
    assert plain["identity"]["learning_rate"] == balanced["identity"]["learning_rate"] == 0.0002
    assert plain["identity"]["subset_sha256"] == balanced["identity"]["subset_sha256"]
    assert plain["identity"]["diagnostic"]["loss_mode"] != balanced["identity"]["diagnostic"]["loss_mode"]
    assert plain["history"][0]["reconstruction"] == balanced["history"][0]["reconstruction"]
    plain_weights = torch.load(plain_ckpt / "epoch-00000.pt", weights_only=True)["model"]
    balanced_weights = torch.load(balanced_ckpt / "epoch-00000.pt", weights_only=True)["model"]
    assert all(torch.equal(weight, balanced_weights[name]) for name, weight in plain_weights.items())
    assert (plain_dir / "epoch-00000/comparison-01.png").is_file()
    assert (plain_dir / "step-00001/comparison-01.png").is_file()
    assert (plain_dir / "step-00003/evaluation.json").is_file()
    assert (balanced_dir / "step-00003/comparison-01.png").is_file()
    plain_steps = json.loads((plain_dir / "step_metrics.json").read_text())
    balanced_steps = json.loads((balanced_dir / "step_metrics.json").read_text())
    assert [row["step"] for row in plain_steps] == [1, 2, 3, 4]
    assert plain_steps[0]["objective_loss"] == plain_steps[0]["batch_before_update"]["l1"]
    batch = balanced_steps[0]["batch_before_update"]
    assert balanced_steps[0]["objective_loss"] == pytest.approx((batch["foreground_l1"] + batch["background_l1"]) / 2)
    assert set(plain_steps[0]["gradient_l2_before_update"]) == {"output_conv", "text_encoder"}
    assert all(norm > 0 for norm in plain_steps[0]["gradient_l2_before_update"].values())

    with pytest.raises(ValueError, match="already has artifacts"):
        run_s3_diagnostic(*args, **options)
    with pytest.raises(ValueError, match="requires a saved epoch"):
        run_s3_diagnostic(*args, run_name="empty", resume=True, device="cpu")

    cfg["s3_diagnostic"]["epochs"] = 2
    resumed = run_s3_diagnostic(*args, resume=True, **options)
    assert resumed["history"][-1]["step"] == 8
    assert json.loads((plain_dir / "step_metrics.json").read_text())[:4] == plain_steps
    assert all(path.read_bytes() == b"original seed45 evidence" for path in preserved)
