from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageDraw
import pytest
import torch

from data.build_manifest import MANIFEST_COLUMNS, write_csv
from data.loader import IAMWordDataset, load_config
from data.split_manifest import build_splits
from models.generator import Generator
from models.generator_s3_memorization import (
    inspect_memorization, memorization_metrics, memorization_paths,
    prepare_memorization_subset, run_memorization,
)


@pytest.fixture
def memorization_data(tmp_path):
    cfg = {**load_config(), "split_hash": None, "min_eligible_targets": 4}
    root = tmp_path / "iam"
    root.mkdir()
    rows = []
    words = ("got", "out", "the", "one")
    for writer in range(10):
        form = f"a01-{writer:03d}u"
        for i, word in enumerate(words * 3):
            sample_id = f"{form}-00-{i:02d}"
            filename = f"{sample_id}.png"
            image = Image.new("L", (60, 24), 255)
            ImageDraw.Draw(image).text((4, 4), word, fill=0)
            image.save(root / filename)
            rows.append((sample_id, filename, form, str(writer), word, len(word), "true", ""))
    master, split = tmp_path / "presplit.csv", tmp_path / "split"
    write_csv(master, MANIFEST_COLUMNS, rows)
    cfg["split_hash"] = build_splits(root, master, split, cfg)["split_hash"]
    train, val = split / "manifest_train.csv", split / "manifest_val.csv"
    dataset = IAMWordDataset(train, "train", cfg, root=root)
    targets = []
    for word in words:
        item = next(sample for sample in dataset.targets if sample.text == word)
        targets.append({"sample_id": item.word_id, "intended_word": word})
    cfg["s3_memorization"] = {**cfg["s3_memorization"], "targets": targets, "preview_updates": [1, 2]}
    audit = tmp_path / "ink_audit.json"
    audit.write_text(json.dumps({"split_hash": cfg["split_hash"], "exclusions": {"train": {}, "val": {}}}))
    return root, train, val, audit, cfg, tmp_path / "Module2"


def test_memorization_metrics_distinguish_ink_overlap():
    target = torch.tensor([[[[-1.0, -1.0, 1.0, 1.0]]]])
    prediction = torch.tensor([[[[-1.0, 1.0, -1.0, 1.0]]]])
    threshold = {"ink_threshold": 0.5, "saturation_threshold": 0.99}
    scored = memorization_metrics(prediction, target, threshold)
    assert scored["foreground_l1"] == scored["background_l1"] == 1
    assert scored["ink_intersection_pixels"] == 1
    assert scored["ink_precision"] == scored["ink_recall"] == 0.5
    assert scored["ink_iou"] == pytest.approx(1 / 3)
    assert scored["white_saturation_fraction"] == scored["dark_saturation_fraction"] == 0.5
    assert memorization_metrics(torch.ones_like(target), target, threshold)["ink_precision"] == 0


def test_curated_words_use_identical_non_text_inputs(memorization_data):
    root, train, _, _, cfg, _ = memorization_data
    targets = cfg["s3_memorization"]["targets"]
    dataset = IAMWordDataset(train, "train", cfg, root=root)
    subset = prepare_memorization_subset(dataset, cfg, targets, seed=45)
    single = prepare_memorization_subset(dataset, cfg, targets[:1], seed=45)
    assert len(set(row["intended_word"] for row in subset.samples)) == 4
    assert len({tuple(ids.tolist()) for ids in subset.ids}) == 4
    assert torch.equal(subset.masks, single.masks.expand_as(subset.masks))
    assert torch.equal(subset.noise, single.noise.expand_as(subset.noise))
    assert torch.equal(subset.styles, single.styles.expand_as(subset.styles))
    assert subset.fingerprint() == prepare_memorization_subset(dataset, cfg, targets, seed=45).fingerprint()
    with pytest.raises(ValueError, match="distinct sample IDs"):
        prepare_memorization_subset(dataset, cfg, [targets[0]] * 4, seed=45)
    with pytest.raises(ValueError, match="IAM label"):
        prepare_memorization_subset(dataset, cfg, [{**targets[0], "intended_word": "cat"}], seed=45)
    filtered = IAMWordDataset(train, "train", cfg, root=root, invalid_ids=[targets[0]["sample_id"]])
    with pytest.raises(ValueError, match="ink exclusions"):
        prepare_memorization_subset(filtered, cfg, targets[:1], seed=45)


def test_single_word_checkpoints_follow_updates_and_preserve_old_runs(memorization_data, monkeypatch):
    _, train, _, _, _, writable = memorization_data
    marker = writable / "checkpoints/m2-t3-s3-diagnostic/seed45-diagnostic/balanced-l1/epoch-00060.pt"
    marker.parent.mkdir(parents=True)
    marker.write_bytes(b"preserved checkpoint")
    before = Path.open

    def reject_locked_read(path, *args, **kwargs):
        assert "locked_test" not in path.parts
        return before(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", reject_locked_read)
    opts = {"run_name": "strokes", "arm": "single", "device": "cpu"}
    report = run_memorization(*memorization_data, updates=12, **opts)
    out, checkpoints = memorization_paths(writable, "strokes", "single")
    assert report["s3_status"] == "diagnostic_only"
    assert report["completed_updates"] == 12
    assert [r["step"] for r in report["snapshots"]] == [0, 1, 2, 10, 12]
    assert (out / "step-00010/comparison-01.png").is_file()
    metrics = json.loads((out / "step_metrics.json").read_text())
    assert [r["step"] for r in metrics] == list(range(1, 13))
    assert all(norm > 0 for norm in metrics[0]["gradient_l2_before_update"].values())
    last = checkpoints / "step-00012.pt"
    digest = sha256(last.read_bytes()).digest()
    assert torch.load(last, weights_only=True)["optimizer"]["state"]
    with pytest.raises(ValueError, match="already has artifacts"):
        run_memorization(*memorization_data, updates=12, **opts)
    resumed = run_memorization(*memorization_data, updates=13, resume=True, **opts)
    assert resumed["completed_updates"] == 13
    assert json.loads((out / "step_metrics.json").read_text())[:12] == metrics
    assert sha256(last.read_bytes()).digest() == digest
    assert marker.read_bytes() == b"preserved checkpoint"
    with pytest.raises(ValueError, match="through 1000"):
        run_memorization(*memorization_data, updates=1001, **opts)


def test_four_word_probe_changes_only_ids_and_captures_decoder(memorization_data, monkeypatch):
    writable = memorization_data[-1]
    report = run_memorization(*memorization_data, run_name="strokes", arm="four", updates=2, device="cpu")
    out, checkpoints = memorization_paths(writable, "strokes", "four")
    weights = checkpoints / "step-00002.pt"
    before = sha256(weights.read_bytes()).digest()
    original = Generator.forward
    calls = []

    def check_inputs(model, ids, mask, style, noise):
        assert not torch.is_grad_enabled() and not model.training
        assert len({tuple(ids[i].tolist()) for i in range(len(ids))}) == 5
        for fixed_input in (mask, style, noise):
            assert torch.equal(fixed_input, fixed_input[:1].expand_as(fixed_input))
        images = original(model, ids, mask, style, noise)
        calls.append(images.cpu())
        return images

    monkeypatch.setattr(Generator, "forward", check_inputs)
    probe = inspect_memorization(out, checkpoints, "tog", capture_decoder=True)
    assert report["completed_updates"] == probe["checkpoint_step"] == 2
    assert probe["generated_text"] == ["got", "out", "the", "one", "tog"]
    assert len(probe["generated_to_target_metrics"]) == 5
    assert all(len(row) == 4 for row in probe["generated_to_target_metrics"])
    assert probe["pairwise_generated_l1"][0][1] > 0
    folder = out / "step-00002/text-probe-tog-decoder"
    stats = json.loads((folder / "decoder-feature-stats.json").read_text())
    activations = torch.load(folder / "decoder-activations.pt", weights_only=True)
    assert stats["decoder_relu_1"]["shape"] == [5, 128, 2, 16]
    assert stats["pre_tanh"]["shape"] == [5, 1, 32, 128]
    torch.testing.assert_close(activations["pre_tanh"].tanh(), calls[0])
    assert sha256(weights.read_bytes()).digest() == before
