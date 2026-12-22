"""Correction-stage safeguards, human review gates and real network interfaces."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import corrective
from data.loader import WriterEpochSampler, load_config
from infer import load_pipeline_checkpoint
from models.generator import Generator
from models.reader import Reader
from models.writer_check import WriterCheck
from tests.test_joint_gan import SyntheticWords, assert_equal_state
from train import JointData, JointGAN, _models, file_digest, model_config


class PilotWords(SyntheticWords):
    def __init__(self, cfg, split):
        super().__init__(cfg, split)
        self.targets = [
            SimpleNamespace(word_id=f"{split}-{index}", text=text, writer=f"{split}-{index % 2}")
            for index, text in enumerate(word for word in corrective.VOCABULARY for _ in range(2))
        ]
        self.target_indices = {f"{split}-{writer}": list(range(writer, len(self.targets), 2))
                               for writer in (0, 1)}


@pytest.fixture
def inputs(tmp_path):
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    train, val = PilotWords(cfg, "train"), PilotWords(cfg, "val")
    identity = {"split_hash": cfg["split_hash"], "ink_audit_sha256": "audit",
                "reader_sha256": "reader", "vocabulary": list(corrective.VOCABULARY)}
    data = JointData(train, val, WriterEpochSampler(train, cap=1, seed=50), list(range(len(val.targets))), identity,
                     Reader(), WriterCheck(cfg, 2))
    model_cfg = model_config(cfg)
    source_model_cfg = {k: v for k, v in model_cfg.items()
                        if k not in {"num_refs", "style_groupnorm_groups", "style_leaky_slope"}}
    s3 = tmp_path / "s3.pt"
    source = {"identity": {**identity, "model_config": source_model_cfg, "loss_mode": "balanced-l1", "seed": 45,
                          "steps_per_epoch": 25},
              "model": Generator(model_cfg).state_dict(), "epoch": 842, "step": 21050,
              "best_validation_epoch": 842, "best_validation_l1": 0.2,
              "history": [{"epoch": 842, "step": 21050, "validation_l1": 0.2}]}
    torch.save(source, s3)
    gan = JointGAN(cfg, data.reader, data.writer_check)
    control = tmp_path / "control.pt"
    torch.save({"identity": {"artifacts": identity, "model_config": model_cfg}, "epoch": 19, "step": 5320,
                "models": {key: model.state_dict() for key, model in _models(gan).items()}}, control)
    return data, cfg, s3, control


def make_run(inputs, tmp_path):
    data, cfg, s3, control = inputs
    return corrective.CorrectionRun(data, cfg, tmp_path, "trial", s3, file_digest(s3),
                                    control, file_digest(control))


def test_actual_warm_start_format_verified_on_cpu(inputs, tmp_path):
    data, cfg, s3, _ = inputs
    with pytest.raises(ValueError, match="SHA-256"):
        corrective.verify_s3(s3, cfg, data.identity, "wrong")
    with pytest.raises(ValueError, match="best-validation"):
        corrective.verify_s3(s3, cfg, data.identity, file_digest(s3), expected_epoch=1000)
    run = make_run(inputs, tmp_path)
    initial = corrective._load(run.checkpoints / "initial.pt")
    assert initial["step"] == 0 and len(run.pilot.truths) == 24
    assert not any(opt["state"] for opt in initial["optimizers"].values())
    assert_equal_state(initial["models"]["generator"], corrective._load(s3)["model"])
    # Repeat preflight with unchanged data, preserving the shared initialization.
    assert run.preflight() == make_run(inputs, tmp_path).preflight()


def test_reconstruction_isolation_and_adversarial_calibration(inputs):
    data, cfg, _, _ = inputs
    gan = JointGAN(cfg, data.reader, data.writer_check)
    batch = gan.batch_to_device(corrective.collate_words([data.train[0], data.train[1]]))
    noise = gan.noise(2, torch.Generator().manual_seed(50))
    before = {name: tensor.clone() for name, tensor in gan.inspector.state_dict().items()}
    metrics = corrective.train_update(gan, batch, noise, {"reconstruction": 1.0})
    assert metrics["total_loss"] == metrics["reconstruction_loss"] > 0
    assert not gan.opt_d.state
    assert_equal_state(before, gan.inspector.state_dict())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in gan.style_encoder.parameters())
    calibration = corrective.calibrate_objective(gan, batch, noise, "adversarial")
    assert 0 < calibration["weight"] <= 0.10
    assert calibration["weight"] * calibration["introduced_grad"] <= calibration["reconstruction_grad"] / 2
    corrective.train_update(gan, batch, noise, {"reconstruction": 1.0, "adversarial": calibration["weight"]})
    assert {int(v["step"]) for v in gan.opt_d.state.values()} == {1}
    assert {int(v["step"]) for v in gan.opt_g.state.values()} == {2}
    assert all(p.grad is None for model in (gan.reader, gan.writer_check) for p in model.parameters())


def test_resume_accounts_for_failed_block_and_never_trains_twice(inputs, tmp_path, monkeypatch):
    run = make_run(inputs, tmp_path)
    parent = run.checkpoints / "initial.pt"
    stage = "b-reconstruction"
    monkeypatch.setitem(corrective.CAPS, stage, 21)
    monkeypatch.setattr(corrective, "_geometry", lambda *args: {"collapsed": 0, "samples": 24})
    original = corrective.train_update

    def disconnect(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(corrective, "train_update", disconnect)
        with pytest.raises(KeyboardInterrupt):
            run._run(stage, parent, {"reconstruction": 1.0}, 21)
    assert run.budget()[stage] == 20
    assert not run.path(stage).exists()
    run = make_run(inputs, tmp_path)
    run._run(stage, parent, {"reconstruction": 1.0}, 21)
    result = run.status(stage)
    assert result["status"] == "complete"
    assert (result["reserved_updates"], result["saved_updates"]) == (21, 1)
    assert corrective._load(run.path(stage))["cursor"] == 1
    digest = file_digest(run.path(stage))
    run._run(stage, parent, {"reconstruction": 1.0}, 21)
    assert file_digest(run.path(stage)) == digest
    assert original is corrective.train_update


def test_human_gate_and_candidate_export(inputs, tmp_path, monkeypatch):
    run = make_run(inputs, tmp_path)
    stage = "b-reconstruction"
    monkeypatch.setitem(corrective.CAPS, stage, 1)
    monkeypatch.setattr(corrective, "_geometry", lambda *args: {"collapsed": 0, "samples": 24})
    run._run(stage, run.checkpoints / "initial.pt", {"reconstruction": 1.0}, 1)
    folder = run.review_pack("primary", (stage,))
    assert "label" not in (folder / "responses-template.csv").read_text()
    key = json.loads((folder / "private/key.json").read_text())["items"]
    submissions = [folder / f"reviewer-{j}.csv" for j in (1, 2)]
    for path in submissions:
        corrective._write_csv(path, ("item_id", "transcription", "strokes_ok"),
                              ({"item_id": entry["item_id"], "transcription": entry["label"], "strokes_ok": "yes"}
                               for entry in key))
    with pytest.raises(ValueError, match="separate"):
        corrective.score_review(folder, [submissions[0]] * 2)
    assert corrective.score_review(folder, submissions)["passed"] == [stage]
    export = run.export(stage, "primary", tmp_path / "inference")
    load_pipeline_checkpoint(export.parent, run.cfg, "cpu")
    run.continue_training("continue-reconstruction", stage, "primary", updates=1)
    assert corrective._load(run.path("continue-reconstruction"))["step"] == 2
    assert sum(run.budget().values()) == 1
    review = run.out / "reviews/continue-reconstruction"
    assert (review / "private/key.json").is_file()


def test_spatial_stop_is_conservative():
    real = torch.ones((24, 1, 32, 128))
    real[..., 15:20, 10:70] = -1
    blank = torch.ones_like(real)
    assert corrective._geometry(blank, real)["collapsed"] == len(real)
    assert corrective._geometry(real, real)["collapsed"] == 0
    assert sum(corrective.CAPS.values()) == 200
