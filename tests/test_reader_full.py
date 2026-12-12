from hashlib import sha256
import json

import pytest
import torch

from data.smoke_loader import smoke_loader
from models.reader import Reader, select_s2_targets, train_reader
from tests.test_data import iam_split


@pytest.fixture
def full_inputs(iam_split, tmp_path):
    root, split, cfg = iam_split
    train = split / "manifest_train.csv"
    val = split / "manifest_val.csv"
    t5 = tmp_path / "t5"
    smoke_loader(root, train, val, cfg, t5, workers=0, batches=2)
    words, _, split_hash, audit_hash = select_s2_targets(root, train, cfg, t5)
    s2 = tmp_path / "s2"
    s2.mkdir()
    s2_checkpoint = s2 / "s2_best.pt"
    torch.save({"model": Reader().state_dict()}, s2_checkpoint)
    report = {
        "settings": {"split_hash": split_hash, "ink_audit_sha256": audit_hash,
                     "word_ids": [word.word_id for word in words]},
        "fit_words": 200, "fit_cer": 0.01, "s2_cer_passed": True, "t03_gradient_passed": True,
        "checkpoint_sha256": sha256(s2_checkpoint.read_bytes()).hexdigest(),
    }
    (s2 / "s2_report.json").write_text(json.dumps(report), encoding="utf-8")
    cfg["reader_train_batch_size"] = 8
    test = split / "locked_test" / "manifest_test.csv"
    test.rename(test.with_name("unavailable_for_reader_training.csv"))
    return (root, train, val, cfg), t5, s2


def test_full_reader_checkpoint_recovery_resume_and_validation(full_inputs, tmp_path):
    inputs, t5, s2 = full_inputs
    out = tmp_path / "full"
    common = {"t5_dir": t5, "s2_dir": s2, "workers": 0, "device": "cpu"}
    first = train_reader(*inputs, out, 44, epochs=1, **common)
    assert first["epochs_completed"] == 1 and not first["resume_verified"]
    assert first["validation_samples"] == 32
    assert first["history"][0]["step"] == 4
    checkpoint = out / "epoch-00001.pt"
    original = torch.load(checkpoint, weights_only=True)
    assert original["optimizer"]["state"] and original["torch_rng"].dtype == torch.uint8
    (out / "best.pt").write_bytes(b"truncated")  # The epoch checkpoint can repair the best snapshot.

    resumed = train_reader(*inputs, out, 44, checkpoint, epochs=4, **common)
    assert resumed["resume_events"] == [{"from_epoch": 1, "from_step": 4,
                                         "continued_epoch": 2, "continued_step": 8}]
    assert resumed["t03_gradient_passed"]
    assert [path.name for path in sorted(out.glob("epoch-*.pt"))] == [
        "epoch-00002.pt", "epoch-00003.pt", "epoch-00004.pt",
    ]
    assert resumed["validation_samples"] == 32
    assert resumed["best_val_cer"] == min(item["val_cer"] for item in resumed["history"])
    best = torch.load(out / "best.pt", weights_only=True)
    assert resumed["best_epoch"] == best["epoch"]
    assert resumed["checkpoint_sha256"] == sha256((out / "best.pt").read_bytes()).hexdigest()

    # Compare resume against four uninterrupted epochs with the same RNG and sampler.
    continuous = tmp_path / "uninterrupted"
    train_reader(*inputs, continuous, 44, epochs=4, **common)
    restarted_weights = torch.load(out / "epoch-00004.pt", weights_only=True)["model"]
    continuous_weights = torch.load(continuous / "epoch-00004.pt", weights_only=True)["model"]
    assert all(torch.equal(value, continuous_weights[key]) for key, value in restarted_weights.items())

    rerun = train_reader(*inputs, out, 44, out / "epoch-00004.pt", epochs=4, **common)
    assert rerun["resume_verified"] and rerun["resume_events"] == resumed["resume_events"]
    with pytest.raises(ValueError, match="latest"):
        train_reader(*inputs, out, 44, out / "epoch-00003.pt", epochs=5, **common)


def test_full_reader_requires_passing_s2_and_matching_checkpoint(full_inputs, tmp_path):
    inputs, t5, s2 = full_inputs
    report_file = s2 / "s2_report.json"
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["s2_cer_passed"] = False
    report_file.write_text(json.dumps(report), encoding="utf-8")
    out = tmp_path / "full"
    with pytest.raises(ValueError, match="passing S2"):
        train_reader(*inputs, out, 44, t5_dir=t5, s2_dir=s2, epochs=1, workers=0, device="cpu")
    report["s2_cer_passed"] = True
    report_file.write_text(json.dumps(report), encoding="utf-8")
    (s2 / "s2_best.pt").write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="checkpoint differs"):
        train_reader(*inputs, out, 44, t5_dir=t5, s2_dir=s2, epochs=1, workers=0, device="cpu")
    assert not out.exists()


def test_lower_rate_trial_preserves_original_run_and_can_resume(full_inputs, tmp_path):
    inputs, t5, s2 = full_inputs
    original = tmp_path / "full"
    trial = tmp_path / "lower-rate"
    common = {"t5_dir": t5, "s2_dir": s2, "workers": 0, "device": "cpu"}
    baseline = train_reader(*inputs, original, 44, epochs=1, **common)
    source = original / "epoch-00001.pt"
    original_hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in original.iterdir()}
    with pytest.raises(ValueError, match="Checkpoint training settings"):
        train_reader(*inputs, original, 44, source, epochs=2, resume_learning_rate=0.0003, **common)

    report = train_reader(*inputs, trial, 44, source, epochs=2, resume_learning_rate=0.0003, **common)
    checkpoint = trial / "epoch-00002.pt"
    state = torch.load(checkpoint, weights_only=True)
    assert report["best_epoch"] == state["epoch"] == 2
    assert report["resume_trial"]["source_best_val_cer"] == baseline["best_val_cer"]
    assert report["resume_trial"]["source_checkpoint_sha256"] == original_hashes[source.name]
    assert state["optimizer"]["param_groups"][0]["lr"] == 0.0003
    assert {int(item["step"]) for item in state["optimizer"]["state"].values()} == {8}

    resumed = train_reader(*inputs, trial, 44, checkpoint, epochs=3, resume_learning_rate=0.0003, **common)
    assert resumed["resume_trial"] == report["resume_trial"]
    assert resumed["resume_events"][-1] == {"from_epoch": 2, "from_step": 8,
                                           "continued_epoch": 3, "continued_step": 12}
    assert resumed["best_val_cer"] == min(item["val_cer"] for item in resumed["history"][1:])
    assert resumed["validation_cer_passed"] == (resumed["best_val_cer"] <= 0.20)
    assert original_hashes == {path.name: sha256(path.read_bytes()).hexdigest() for path in original.iterdir()}
