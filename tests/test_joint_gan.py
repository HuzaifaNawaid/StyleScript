"""S6/S7 integration with the real networks and synthetic crops."""

from copy import deepcopy
import json
from math import isfinite
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from bridge import validate_words
from data.loader import IAMWordDataset, WriterEpochSampler, collate_words, load_config
from infer import export_inference, generate_document_words, load_pipeline_checkpoint
from models.generator import Generator
from models.reader import Reader
from models.text_encoder import encode_word
from models.writer_check import BODY_KEYS, WriterCheck
from tests.test_data import iam_split
from train import (JointData, JointGAN, _warm_start, file_digest, load_joint_run,
                   model_config, prepare_joint_data, run_joint)
from vision.assignment import build_assignment, tokens


class SyntheticWords:
    def __init__(self, cfg, split):
        self.cfg = cfg
        self.split = split
        self.targets = [
            SimpleNamespace(word_id=f"{split}-{index}", text=text, writer=f"{split}-{index % 2}")
            for index, text in enumerate(("the", "and", "you", "read", "write"))
        ]
        self.target_indices = {f"{split}-0": [0, 2, 4], f"{split}-1": [1, 3]}

    def __getitem__(self, key):
        index, epoch = key if isinstance(key, tuple) else (key, 0)
        sample = self.targets[index]
        rng = torch.Generator().manual_seed(10_000 * epoch + 100 * index + (self.split == "val"))
        refs = torch.rand((10, 1, 32, 128), generator=rng).mul(2).sub(1)
        target = torch.rand((1, 32, 128), generator=rng).mul(2).sub(1)
        ids, length, mask = encode_word(sample.text, self.cfg)
        return refs, target, ids, length, mask, index % 2 if self.split == "train" else None, (sample.word_id, ())


@pytest.fixture
def setup():
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    torch.manual_seed(123)
    train, val = SyntheticWords(cfg, "train"), SyntheticWords(cfg, "val")
    data = JointData(train, val, WriterEpochSampler(train), [0, 1, 2], {"split_hash": cfg["split_hash"]},
                     Reader(), WriterCheck(cfg, 2))
    return cfg, data


def assert_equal_state(expected, actual):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(expected, actual)
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key in expected:
            assert_equal_state(expected[key], actual[key])
    elif isinstance(expected, (tuple, list)):
        assert len(expected) == len(actual)
        for left, right in zip(expected, actual):
            assert_equal_state(left, right)
    else:
        assert expected == actual


def test_s6_joint_gradient_and_update_isolation(setup):
    cfg, data = setup
    gan = JointGAN(cfg, data.reader, data.writer_check)
    batch = gan.batch_to_device(collate_words([data.train[0], data.train[1]]))
    noise = gan.noise(2)
    assert batch[0].shape == (2, 10, 1, 32, 128)
    assert gan.style_encoder(batch[0]).shape == (2, 128)
    fake = gan.synthesize(batch, noise)
    assert fake.shape == (2, 1, 32, 128) and fake.dtype == torch.float32
    assert torch.isfinite(fake).all() and fake.min() >= -1 and fake.max() <= 1
    for judge, objective in ((gan.reader, lambda image: gan.reader.reader_loss(image, batch[2], batch[3])),
                             (gan.writer_check, lambda image: gan.writer_check.writer_loss(image, batch[5]))):
        image = fake.detach().requires_grad_(True)
        grad, = torch.autograd.grad(objective(image), (image,))
        assert torch.isfinite(grad).all() and grad.norm() > 0
        assert not judge.training
    g, s, d = gan.generator, gan.style_encoder, gan.inspector
    snapshot = lambda model: deepcopy(model.state_dict())
    g_initial, s_initial, d_initial = snapshot(g), snapshot(s), snapshot(d)
    judges = [snapshot(gan.reader), snapshot(gan.writer_check)]
    scores, real_logits, fake_logits = gan.inspector_step(batch, noise)
    assert real_logits.shape == fake_logits.shape == (2, 1)
    assert scores["inspector_grad"] > 0 and all(map(isfinite, scores.values()))
    assert not gan.opt_g.state and all(p.grad is None for m in (g, s) for p in m.parameters())
    assert_equal_state(g_initial, snapshot(g))
    assert_equal_state(s_initial, snapshot(s))
    assert any(not torch.equal(d_initial[k], v) for k, v in d.named_parameters())
    d_after, d_adam = snapshot(d), deepcopy(gan.opt_d.state_dict())
    scores = gan.generator_step(batch, noise)
    assert all(map(isfinite, scores.values()))
    assert all(scores[name] > 0 for name in ("generator_grad", "text_encoder_grad", "style_encoder_grad"))
    assert any(not torch.equal(g_initial[k], v) for k, v in g.named_parameters())
    assert any(not torch.equal(s_initial[k], v) for k, v in s.named_parameters())
    assert d.training and all(p.requires_grad and p.grad is None for p in d.parameters())
    assert_equal_state(d_after, snapshot(d))
    assert_equal_state(d_adam, gan.opt_d.state_dict())
    for judge, before in zip((gan.reader, gan.writer_check), judges):
        assert_equal_state(before, snapshot(judge))
        assert not judge.training and all(p.grad is None and not p.requires_grad for p in judge.parameters())


def test_s7_exact_mid_epoch_restart_and_run_guards(setup, tmp_path):
    cfg, data = setup
    options = dict(epochs=1, batch_size=2)
    left = run_joint(data, cfg, tmp_path, "uninterrupted", **options)
    partial = run_joint(data, cfg, tmp_path, "restart", stop_after_updates=1, **options)
    assert (partial["epoch"], partial["batch_offset"], partial["step"]) == (0, 1, 1)
    saved = load_joint_run(partial["checkpoint_dir"])
    assert all(int(slot["step"]) == 1 for opt in saved["optimizers"].values() for slot in opt["state"].values())
    resumed = run_joint(data, cfg, tmp_path, "restart", resume=True, **options)
    assert (resumed["epoch"], resumed["batch_offset"], resumed["step"]) == (1, 0, 3)
    assert resumed["resume_events"][0]["step"] == 1
    left_state, right_state = [load_joint_run(result["checkpoint_dir"]) for result in (left, resumed)]
    for key in ("models", "optimizers", "rng"):
        assert_equal_state(left_state[key], right_state[key])
    assert left_state["history"][0]["validation"] == right_state["history"][0]["validation"]
    assert left_state["history"][0]["train"] == right_state["history"][0]["train"]
    accumulator = EventAccumulator(str(Path(resumed["output_dir"]) / "tensorboard")).Reload()
    assert accumulator.Scalars("Inspector/accuracy")[-1].step == 3
    assert accumulator.Scalars("Validation/reader_cer")[-1].step == 3
    assert {"samples.png", "style_swaps.png", "variation.png", "metrics.json"} <= {
        path.name for path in (Path(resumed["output_dir"]) / "validation" / "epoch-00001").iterdir()
    }
    assert (Path(resumed["checkpoint_dir"]) / "best-validation.pt").is_file()
    with pytest.raises(FileExistsError):
        run_joint(data, cfg, tmp_path, "restart", **options)
    changed = deepcopy(cfg)
    changed["joint_gan"]["lr_g"] *= 2
    with pytest.raises(ValueError, match="results directory"):
        run_joint(data, changed, tmp_path, "restart", resume=True, **options)
    with pytest.raises(ValueError, match="absolute update target"):
        run_joint(data, cfg, tmp_path, "restart", resume=True, **options)


def test_s3_warm_start_does_not_load_reconstruction_optimizer(setup, tmp_path):
    cfg, data = setup
    data.identity.update(ink_audit_sha256="audit", reader_sha256="reader")
    cfg_model = model_config(cfg)
    source = Generator(cfg_model)
    checkpoint = tmp_path / "warm.pt"
    torch.save({"identity": {**data.identity, "loss_mode": "balanced-l1", "model_config": cfg_model},
                "model": source.state_dict(), "optimizer": "never load me"}, checkpoint)
    gan = JointGAN(cfg, data.reader, data.writer_check)
    _warm_start(gan, checkpoint, data.identity)
    assert_equal_state(source.state_dict(), gan.generator.state_dict())
    assert not gan.opt_g.state and not gan.opt_d.state


def test_export_and_ordered_v91_document(setup, tmp_path):
    cfg, data = setup
    report = run_joint(data, cfg, tmp_path, "export", epochs=1, stop_after_updates=1, batch_size=2, tensorboard=False)
    path = export_inference(Path(report["checkpoint_dir"]) / "recovery.pt", tmp_path / "exported")
    assert set(torch.load(path, weights_only=True)) == {"style_encoder", "generator"}
    encoder, generator, _ = load_pipeline_checkpoint(path.parent, cfg, "cpu")
    blocks = [{"text": "the rain falls on the quiet garden"}, {"text": "we read a book and write a short note"}]
    words = tokens(blocks)
    assert len(words) == 16
    refs = data.val[0][0]
    generated = generate_document_words(words, refs, encoder, generator, 45)
    assert generated.shape == (16, 1, 32, 128) and generated.dtype == torch.float32
    assert torch.equal(generated, validate_words(generated, blocks))
    assert torch.equal(generated, generate_document_words(words, refs, encoder, generator, 45))
    assert torch.equal(generated[0], generate_document_words(words[:1], refs, encoder, generator, 45)[0])
    assert not torch.equal(generated[0], generate_document_words(words[1:2], refs, encoder, generator, 45)[0])
    pages = build_assignment(generated, blocks, tmp_path / "assignment")
    assert pages and (tmp_path / "assignment/assignment.pdf").is_file()
    layout = json.loads((tmp_path / "assignment/layout.json").read_text())
    assert [row["index"] for row in layout] == list(range(16))
    with pytest.raises(ValueError, match="Invalid word"):
        generate_document_words(["The"], refs, encoder, generator, 45)
    with pytest.raises(FileExistsError):
        export_inference(Path(report["checkpoint_dir"]) / "recovery.pt", path.parent)


def test_joint_preflight_matches_frozen_artifacts_and_never_reads_test(iam_split, tmp_path):
    root, split, cfg = iam_split
    train, val = (split / f"manifest_{part}.csv" for part in ("train", "val"))
    (split / "locked_test" / "manifest_test.csv").unlink()
    audit = tmp_path / "ink_audit.json"
    audit.write_text(json.dumps({"split_hash": cfg["split_hash"], "exclusions": {"train": {}, "val": {}}}))
    identity = {"split_hash": cfg["split_hash"], "ink_audit_sha256": file_digest(audit)}
    index_path = split / "training_writer_index.json"
    index = IAMWordDataset(train, "train", cfg, root=root).writer_indices
    index_path.write_text(json.dumps(index))
    paths = []
    for kind, model in (("reader", Reader()), ("writer_check", WriterCheck(cfg, len(index)))):
        folder = tmp_path / kind
        folder.mkdir()
        path = folder / "best.pt"
        state = {"identity": identity, "epoch": 2, "model": model.state_dict()}
        if kind == "writer_check":
            state.update(writer_index=index, body_config={key: cfg[key] for key in BODY_KEYS})
            (folder / index_path.name).write_bytes(index_path.read_bytes())
        torch.save(state, path)
        (folder / f"{kind}_report.json").write_text(json.dumps({
            **identity, "best_epoch": 2, "checkpoint_sha256": file_digest(path), "t03_gradient_passed": True,
            "validation_cer_passed": True, "top1_passed": True,
        }))
        paths.append(path)
    data = prepare_joint_data(root, train, val, audit, cfg, *paths, vocabulary_size=1)
    assert data.identity["vocabulary"] == ["abcdefgh"]
    assert all(data.train.targets[i].text == "abcdefgh" for i, _ in data.sampler)
    assert data.train.writers.isdisjoint(data.val.writers)
    paths[-1].with_name(index_path.name).write_text(json.dumps({writer: idx + 1 for writer, idx in index.items()}))
    with pytest.raises(ValueError, match="indices|index|items"):
        prepare_joint_data(root, train, val, audit, cfg, *paths, vocabulary_size=1)
