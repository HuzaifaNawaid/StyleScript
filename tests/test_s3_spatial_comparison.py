import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from data.loader import load_config
from models import generator_s3_spatial as spatial
from models.text_encoder import encode_word


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    cfg = load_config()
    settings = cfg["s3_spatial_comparison"]
    settings.update(milestone_updates=[0, 1, 3, 8], recovery_every=2)
    samples = settings["targets"]
    words = [SimpleNamespace(word_id=row["sample_id"], text=row["intended_word"], writer=f"{i:03d}")
             for i, row in enumerate(samples)]

    class Dataset:
        targets = words

        def target_item(self, i):
            row = samples[i]
            image = torch.ones(1, 32, 128)
            image[..., 12:16, 1:5] = -1
            if row["cohort"] == "wide":
                edge = spatial.baseline_last_conditioned_column(len(row["intended_word"])) + 1
                image[..., 12:16, edge:edge + 4] = -0.7
            return image, encode_word(row["intended_word"], cfg)[0], None

    monkeypatch.setattr(spatial, "_verify_inputs", lambda *args: (Dataset(), "split", "audit"))
    source = tmp_path / "historical-subset.json"
    source.write_text(json.dumps({
        "samples": [{"sample_id": w.word_id, "intended_word": w.text, "writer_id": w.writer} for w in words]
        + [{"sample_id": f"other-{i}"} for i in range(184)],
        "identity": {"split_hash": "split", "ink_audit_sha256": "audit", "subset_sha256": "historical"},
    }))
    return (None, None, None, None, cfg, tmp_path / "Drive"), source


def test_preflight_verifies_frozen_cohorts_and_region_metrics(comparison):
    args, source = comparison
    subset, identity = spatial.prepare_spatial_comparison(*args[:-1], source)
    assert len(subset.samples) == 16
    score = spatial.spatial_metrics(subset, subset.images, identity["thresholds"])
    assert score["cohorts"]["wide"]["ink_iou"] == 1
    assert score["cohorts"]["narrow"]["target_ink_pixels"] == 0
    assert score["cohorts"]["narrow"]["extra_ink_fraction"] == 0
    white = spatial.spatial_metrics(subset, torch.ones_like(subset.images), identity["thresholds"])
    assert white["cohorts"]["wide"]["ink_iou"] == 0
    assert white["cohorts"]["wide"]["ink_recall"] == 0
    with pytest.raises(ValueError, match="distinct sample IDs"):
        args[-2]["s3_spatial_comparison"]["targets"][1].update(sample_id=subset.samples[0]["sample_id"])
        spatial.prepare_spatial_comparison(*args[:-1], source)


def test_spatial_metrics_categorize_formal_targets_from_legacy_reach():
    images = torch.ones(3, 1, 32, 128)
    images[0, :, 1, 80] = -1
    real = SimpleNamespace(images=images, samples=[
        {"intended_word": "one"}, {"intended_word": "are"}, {"intended_word": "quickly"},
    ])
    predicted = images.clone()
    predicted[1, :, 1, 80] = -1
    metrics = spatial.spatial_metrics(real, predicted, {"ink_threshold": 0.5})
    assert [row["cohort"] for row in metrics["samples"]] == [
        "ink_beyond_limit", "blank_beyond_limit", "no_unreachable_columns",
    ]
    assert metrics["cohorts"]["ink_beyond_limit"]["ink_iou"] == 1
    assert metrics["cohorts"]["blank_beyond_limit"]["extra_ink_fraction"] == pytest.approx(1 / (32 * 48))
    assert metrics["cohorts"]["no_unreachable_columns"]["ink_iou"] is None
    assert metrics["right_region"]["ink_iou"] == 0.5


def test_paired_stages_recover_one_arm_and_resume_mid_epoch(comparison, monkeypatch):
    args, source = comparison
    root = args[-1]
    legacy = root / "checkpoints/m2-t3-s3/seed45-balanced-l1-200/epoch-01000.pt"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"existing evidence")
    options = {"run_name": "trial", "source_subset": source, "device": "cpu"}
    original_arm = spatial._run_arm

    def interrupted(*a, variant, **kw):
        if variant == "global-residual":
            raise InterruptedError("one arm finished")
        return original_arm(*a, variant=variant, **kw)

    monkeypatch.setattr(spatial, "_run_arm", interrupted)
    with pytest.raises(InterruptedError):
        spatial.run_spatial_comparison(*args, target_updates=1, **options)
    monkeypatch.setattr(spatial, "_run_arm", original_arm)
    reports = spatial.run_spatial_comparison(*args, target_updates=3, resume=True, **options)
    assert all(arm["completed_updates"] == 3 for arm in reports.values())
    assert len({arm["initial_shared_sha256"] for arm in reports.values()}) == 1
    assert reports["baseline"]["trainable_parameters"] == 318_145
    assert reports["global-residual"]["trainable_parameters"] == 320_193
    out, ckpts = spatial.spatial_paths(root, "trial")
    for arm in reports:
        assert (ckpts / arm / "step-00001.pt").is_file()
        evidence = out / arm / "step-00003"
        assert (evidence / "comparison-01.png").is_file()
        metrics = json.loads((evidence / "spatial_metrics.json").read_text())
        assert metrics["step"] == 3 and len(metrics["samples"]) == 16
        assert len(list((evidence / "generated").glob("*.png"))) == 16
    blind = spatial.prepare_blind_review(out, 3)
    assert len(list(blind.glob("sheet-*.png"))) == 2
    for name in ("answer-key.csv", "transcriptions.csv"):
        with (blind / name).open() as stream:
            assert len(list(csv.DictReader(stream))) == 32
    with (blind / "transcriptions.csv").open("a") as stream:
        stream.write("keep review notes\n")
    assert spatial.prepare_blind_review(out, 3) == blind
    assert (blind / "transcriptions.csv").read_text().endswith("keep review notes\n")
    with pytest.raises(ValueError, match="already contain artifacts"):
        spatial.run_spatial_comparison(*args, target_updates=8, **options)

    spatial.run_spatial_comparison(*args, target_updates=8, resume=True, **options)
    spatial.run_spatial_comparison(*args, run_name="continuous", source_subset=source, target_updates=8)
    _, continuous = spatial.spatial_paths(root, "continuous")
    for arm in reports:
        actual = torch.load(ckpts / arm / "step-00008.pt", map_location="cpu", weights_only=True)
        expected = torch.load(continuous / arm / "step-00008.pt", map_location="cpu", weights_only=True)
        assert actual["identity"]["variant"] == arm
        assert torch.equal(actual["torch_rng"], expected["torch_rng"])
        assert all(torch.equal(value, expected["model"][key]) for key, value in actual["model"].items())
        assert all(int(x["step"]) == 8 for x in actual["optimizer"]["state"].values())
        assert (ckpts / arm / "step-00000.pt").is_file()
    assert legacy.read_bytes() == b"existing evidence"
    args[-2]["s3_spatial_comparison"]["lr"] = 0.001
    with pytest.raises(ValueError, match="saved comparison differs"):
        spatial.run_spatial_comparison(*args, target_updates=8, resume=True, **options)
