import csv
from hashlib import sha256
import json
from pathlib import Path

import pytest
import torch

from models import generator_s3 as s3
from models.generator import Generator
from models.reader import Reader
from tests.test_generator_s3 import iam_split, s3_data


@pytest.fixture
def reconstruction(s3_data, tmp_path):
    (root, train_csv, val_csv, audit, cfg), excluded = s3_data
    cfg = {
        **cfg,
        "emb_dim": 32, "style_dim": 128, "noise_dim": 8,
        "s3_reconstruction": {
            "seed": 45, "batch_size": 50, "lr": 0.0002, "betas": [0.9, 0.999],
            "max_epochs": 4, "milestone_updates": [4, 16], "validation_samples": 8,
            "ink_threshold": 0.5, "saturation_threshold": 0.99,
        },
    }
    data, split, audit_digest = s3._verify_inputs(root, train_csv, val_csv, audit, cfg)
    subset = s3.prepare_subset(data, cfg, 45)
    reader = tmp_path / "reader.pt"
    torch.save({"model": Reader().state_dict()}, reader)
    original = tmp_path / "original-subset.json"
    original.write_text(json.dumps({
        "samples": subset.samples, "identity": {
            "split_hash": split, "ink_audit_sha256": audit_digest, "subset_sha256": subset.fingerprint(),
            "seed": 45, "model_config": {key: cfg[key] for key in s3.MODEL_KEYS},
            "reader_sha256": sha256(reader.read_bytes()).hexdigest(),
            "batch_size": 16, "learning_rate": 0.001,
        },
    }))
    args = (root, train_csv, val_csv, audit, cfg)
    options = {"original_subset": original, "reader_checkpoint": reader}
    return args, options, excluded


def test_reconstruction_verifies_historic_order_and_fingerprint(reconstruction, monkeypatch):
    args, options, excluded = reconstruction
    orig_open = Path.open

    def check_development_inputs(path, *a, **kw):
        assert "locked_test" not in path.parts
        return orig_open(path, *a, **kw)

    monkeypatch.setattr(Path, "open", check_development_inputs)
    checked = s3.prepare_s3_reconstruction(*args, **options)
    fit = checked.train.samples
    val = checked.validation.samples
    assert len(fit) == 200 and len(val) == 8
    assert not {sample["sample_id"] for sample in fit}.intersection(excluded)
    assert {sample["writer_id"] for sample in fit}.isdisjoint(s["writer_id"] for s in val)

    original = options["original_subset"]
    manifest = json.loads(original.read_text())
    manifest["samples"].reverse()
    original.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="original 200-sample"):
        s3.prepare_s3_reconstruction(*args, **options)
    manifest["samples"].reverse()
    manifest["identity"]["subset_sha256"] = "different preprocessing"
    original.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="original 200-sample"):
        s3.prepare_s3_reconstruction(*args, **options)


def test_reconstruction_milestones_recovery_and_frozen_reader(reconstruction, tmp_path, monkeypatch):
    args, options, _ = reconstruction
    results, checkpoints = tmp_path / "results", tmp_path / "checkpoints"
    reader_before = options["reader_checkpoint"].read_bytes()
    original_before = options["original_subset"].read_bytes()
    original_save = s3._save_evidence
    load_reader = s3.load_frozen_reader
    reader_calls = []

    def tracked_reader(*a, **kw):
        reader = load_reader(*a, **kw)

        def check_frozen(model, _):
            reader_calls.append(1)
            assert not model.training and not torch.is_grad_enabled()
            assert all(not parameter.requires_grad and parameter.grad is None for parameter in model.parameters())

        reader.register_forward_pre_hook(check_frozen)
        return reader

    monkeypatch.setattr(s3, "load_frozen_reader", tracked_reader)

    def interrupt_first_milestone(*a, snapshot, **kw):
        if snapshot == "step-00004":
            raise InterruptedError("synthetic interruption after checkpoint")
        return original_save(*a, snapshot=snapshot, **kw)

    monkeypatch.setattr(s3, "_save_evidence", interrupt_first_milestone)
    with pytest.raises(InterruptedError):
        s3.run_s3_reconstruction(*args, results, checkpoints, target_updates=4, **options, device="cpu")
    assert (checkpoints / "milestones" / "step-00004.pt").is_file()
    before = torch.load(checkpoints / "epoch-00000.pt", weights_only=True)
    with torch.random.fork_rng():
        torch.manual_seed(45)
        fresh = Generator(args[-1]).state_dict()
    assert all(torch.equal(value, before["model"][key]) for key, value in fresh.items())

    monkeypatch.setattr(s3, "_save_evidence", original_save)
    first = s3.run_s3_reconstruction(
        *args, results, checkpoints, target_updates=4, resume=True, **options, device="cpu",
    )
    assert (first["completed_epoch"], first["completed_updates"]) == (1, 4)
    assert first["requested_total_epochs"] == 4
    assert first["reader_generated"]["samples"] == first["reader_ground_truth"]["samples"] == 200
    milestone = results / "step-00004"
    review = milestone / "visual-review.csv"
    with review.open() as stream:
        assert len(list(csv.DictReader(stream))) == 200
    assert len(list(milestone.glob("comparison-*.png"))) == 10
    assert len(list((milestone / "generated").glob("*.png"))) == 200
    assert all("ink_iou" in row and "reader_prediction" in row
               for row in json.loads((milestone / "samples.json").read_text()))
    with review.open("a") as stream:
        stream.write("preserve human review\n")

    with pytest.raises(ValueError, match="explicitly resume"):
        s3.run_s3_reconstruction(*args, results, checkpoints, target_updates=16, **options, device="cpu")
    with pytest.raises(ValueError, match="configured reconstruction milestone"):
        s3.run_s3_reconstruction(*args, results, checkpoints, target_updates=8, resume=True, **options, device="cpu")
    changed = {**args[-1], "s3_reconstruction": {**args[-1]["s3_reconstruction"], "lr": 0.001}}
    with pytest.raises(ValueError, match="different run"):
        s3.run_s3_reconstruction(*args[:-1], changed, results, checkpoints,
                                 target_updates=16, resume=True, **options, device="cpu")

    resumed = s3.run_s3_reconstruction(
        *args, results, checkpoints, target_updates=16, resume=True, **options, device="cpu",
    )
    assert review.read_text().endswith("preserve human review\n")
    assert sorted(path.name for path in checkpoints.glob("epoch-*.pt")) == [
        "epoch-00002.pt", "epoch-00003.pt", "epoch-00004.pt",
    ]
    assert sorted(path.name for path in (checkpoints / "milestones").glob("*.pt")) == [
        "step-00004.pt", "step-00016.pt",
    ]
    actual = torch.load(checkpoints / "epoch-00004.pt", weights_only=True)
    best = torch.load(checkpoints / "best-validation.pt", weights_only=True)
    assert best["epoch"] == resumed["best_validation_epoch"]
    assert best["best_validation_l1"] == min(row["validation_l1"] for row in resumed["history"])
    assert actual["step"] == 16 and actual["python_rng"]
    assert resumed["history"][-1]["train_balanced_l1"] > 0
    assert resumed["history"][-1]["train_l1"] > 0
    assert actual["optimizer"]["param_groups"][0]["betas"] == (0.9, 0.999)
    assert {int(item["step"]) for item in actual["optimizer"]["state"].values()} == {16}

    fresh_checkpoints = tmp_path / "fresh-checkpoints"
    s3.run_s3_reconstruction(*args, tmp_path / "fresh-results", fresh_checkpoints,
                             target_updates=16, **options, device="cpu")
    uninterrupted = torch.load(fresh_checkpoints / "epoch-00004.pt", weights_only=True)
    for key in ("torch_rng", "shuffle_rng"):
        assert torch.equal(actual[key], uninterrupted[key])
    assert all(torch.equal(value, uninterrupted["model"][name]) for name, value in actual["model"].items())
    for param_id, slot in actual["optimizer"]["state"].items():
        assert all(torch.equal(value, uninterrupted["optimizer"]["state"][param_id][name])
                   for name, value in slot.items())
    assert reader_calls
    assert options["reader_checkpoint"].read_bytes() == reader_before
    assert options["original_subset"].read_bytes() == original_before


def test_residual_reconstruction_verifies_baseline_and_exports_blind_evidence(reconstruction, tmp_path):
    args, options, _ = reconstruction
    baseline = s3.prepare_s3_reconstruction(*args, **options)
    prior_dir = tmp_path / "seed45-balanced-l1-200"
    prior_dir.mkdir()
    prior = prior_dir / "subset.json"
    prior_manifest = {"identity": baseline.identity, "samples": baseline.train.samples}
    prior.write_text(json.dumps(prior_manifest))
    previous_bytes = prior.read_bytes()
    residual_options = {**options, "comparison_subset": prior, "spatial_conditioning": "global-residual"}
    ready = s3.prepare_s3_reconstruction(*args, **residual_options)
    assert ready.identity["subset_sha256"] == baseline.identity["subset_sha256"]
    assert ready.identity["validation_subset_sha256"] == baseline.identity["validation_subset_sha256"]
    assert ready.identity["comparison_subset_sha256"] == sha256(previous_bytes).hexdigest()
    assert "spatial_conditioning" not in baseline.identity["model_config"]
    assert ready.identity["model_config"]["spatial_conditioning"] == "global-residual"

    prior_manifest["identity"]["validation_subset_sha256"] = "wrong validation data"
    prior.write_text(json.dumps(prior_manifest))
    with pytest.raises(ValueError, match="previous baseline"):
        s3.prepare_s3_reconstruction(*args, **residual_options)
    prior.write_bytes(previous_bytes)
    with pytest.raises(ValueError, match="baseline manifest"):
        s3.prepare_s3_reconstruction(*args, **options, spatial_conditioning="global-residual")

    out, checkpoints = tmp_path / "residual-results", tmp_path / "residual-checkpoints"
    report = s3.run_s3_reconstruction(*args, out, checkpoints, **residual_options, target_updates=4, device="cpu")
    assert report["spatial_conditioning"] == "global-residual"
    assert report["trainable_parameters"] == 320_193
    assert report["reader_generated"]["samples"] == 200 and report["completed_updates"] == 4
    initial = torch.load(checkpoints / "epoch-00000.pt", weights_only=True)
    with torch.random.fork_rng():
        torch.manual_seed(45)
        fresh = Generator(ready.identity["model_config"]).state_dict()
    assert not initial["optimizer"]["state"]
    assert all(torch.equal(tensor, initial["model"][key]) for key, tensor in fresh.items())
    record = torch.load(checkpoints / "milestones" / "step-00004.pt", weights_only=True)
    assert record["identity"] == ready.identity
    assert record["config"]["spatial_conditioning"] == "global-residual"
    assert {int(slot["step"]) for slot in record["optimizer"]["state"].values()} == {4}

    milestone = out / "step-00004"
    region = json.loads((milestone / "spatial_metrics.json").read_text())
    assert len(region["samples"]) == 200
    assert region["right_region"] == report["right_region"]
    assert region["cohorts"] == report["right_region_cohorts"]
    assert len(list(milestone.glob("comparison-*.png"))) == 10
    blind = milestone / "blind-review"
    assert len(list(blind.glob("sheet-*.png"))) == 13
    for name in ("transcriptions.csv", "answer-key.csv"):
        with (blind / name).open() as stream:
            rows = list(csv.DictReader(stream))
        assert [int(row["number"]) for row in rows] == list(range(1, 201))
    assert {row["sample_id"] for row in rows} == {row["sample_id"] for row in ready.train.samples}
    transcription = blind / "transcriptions.csv"
    with transcription.open("a") as stream:
        stream.write("preserve review notes\n")

    with pytest.raises(ValueError, match="different run"):
        s3.run_s3_reconstruction(*args, out, checkpoints, **options, target_updates=16, resume=True, device="cpu")
    resumed = s3.run_s3_reconstruction(
        *args, out, checkpoints, **residual_options, target_updates=16, resume=True, device="cpu",
    )
    assert resumed["completed_updates"] == 16 and resumed["identity"] == record["identity"]
    assert transcription.read_text().endswith("preserve review notes\n")
    assert prior.read_bytes() == previous_bytes
