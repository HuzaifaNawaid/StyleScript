import json

import pytest
import torch

from evaluation.metrics import cer, corpus_character_counts
from models.reader import Reader, check_frozen_gradient, decode_ctc, load_frozen_reader, reader_loss, select_s2_targets
from tests.test_data import iam_split


def test_reader_contract_and_frozen_checkpoint_gradients(tmp_path):
    model = Reader().eval()
    images = torch.rand(4, 1, 32, 128).mul(2).sub(1)
    ids = torch.zeros(4, 10, dtype=torch.long)
    ids[:, :3] = torch.tensor([3, 1, 20])
    lengths = torch.full((4,), 3, dtype=torch.long)
    probs, steps = model(images)
    assert probs.shape == (32, 4, 27)
    assert steps.dtype == torch.long and steps.tolist() == [32] * 4
    assert torch.allclose(probs.logsumexp(dim=2), torch.zeros(32, 4), atol=1e-6)
    assert torch.isfinite(model.reader_loss(images, ids, lengths))
    ignored = ids.clone()
    ignored[:, 3:] = 26
    assert torch.allclose(model.reader_loss(images, ids, lengths), model.reader_loss(images, ignored, lengths))

    checkpoint = tmp_path / "s2.pt"
    torch.save({"model": model.state_dict()}, checkpoint)
    frozen = load_frozen_reader(checkpoint, bind_loss=False)
    result = check_frozen_gradient(frozen, images, ids, lengths)
    assert result["passed"] and result["reader_frozen"] and result["input_gradient_norm"] > 0
    images.requires_grad_()
    reader_loss(images, ids, lengths, reader=frozen).backward()
    assert images.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in frozen.parameters())


def test_ctc_decode_and_corpus_cer():
    tokens = torch.tensor([[1, 1, 0, 1, 2, 2, 0], [0, 3, 3, 0, 0, 2, 2]]).T
    log_probs = torch.nn.functional.one_hot(tokens, 27).to(torch.float32)
    assert decode_ctc(log_probs) == ["aab", "cb"]
    assert cer("  hello ", "hallo") == pytest.approx(0.2)
    assert corpus_character_counts([("a", "b"), ("abc", "abc")]) == (1, 4)


def test_reader_favors_ctc_blank_on_white_padding():
    model = Reader().eval()
    images = torch.ones(1, 1, 32, 128)
    images[:, :, 6:26, :40] = -1
    with torch.no_grad():
        log_probs, _ = model(images)
    assert log_probs[20:, 0, 0].exp().min() > 0.5


def test_s2_selects_200_seeded_valid_training_words(iam_split, tmp_path):
    root, split, cfg = iam_split
    train = split / "manifest_train.csv"
    # A passing synthetic T5 audit with one excluded training target.
    with train.open(encoding="utf-8") as stream:
        excluded = stream.readlines()[1].split(",", 1)[0]
    t5 = tmp_path / "t5"
    t5.mkdir()
    counts = {"train": {"scanned": 280, "excluded_by_reason": {"blank": 1}},
              "val": {"scanned": 35, "excluded_by_reason": {}}}
    audit = {"split_hash": cfg["split_hash"], "root": str(root), "counts": counts,
             "exclusions": {"train": {excluded: "blank"}, "val": {}}}
    t5_report = {"split_hash": cfg["split_hash"], "ink_audit": counts,
                 "s1_contract_passed": True, "item_t01_passed": True}
    (t5 / "ink_audit.json").write_text(json.dumps(audit), encoding="utf-8")
    report = t5 / "loader_report.json"
    report.write_text(json.dumps(t5_report), encoding="utf-8")

    real_test = split / "locked_test" / "manifest_test.csv"
    real_test.rename(real_test.with_name("unavailable_for_s2.csv"))
    words, (images, ids, lengths), split_hash, _ = select_s2_targets(root, train, cfg, t5)
    assert split_hash == cfg["split_hash"]
    assert len({word.word_id for word in words}) == 200
    assert all(word.word_id != excluded and word.eligible for word in words)
    assert images.shape == (200, 1, 32, 128) and ids.shape == (200, 10) and lengths.shape == (200,)
    repeated, *_ = select_s2_targets(root, train, cfg, t5)
    assert repeated == words

    t5_report["item_t01_passed"] = False
    report.write_text(json.dumps(t5_report), encoding="utf-8")
    with pytest.raises(ValueError, match="passing T5 report"):
        select_s2_targets(root, train, cfg, t5)
