import json
from pathlib import Path

import jiwer
import pytest

from data.loader import Word, load_config
from evaluation.demo_transcriptions import demo_transcriptions
from evaluation.metrics import cer, normalize, wer
from evaluation.prepare_transcriptions import generation_plan, read_p5_words
from evaluation.score_transcriptions import score_transcriptions, summarize
from tests.test_data import iam_split


@pytest.mark.parametrize("ref,hyp", [
    ("hello", "hallo"), (" two\t words\n", "one word "), ("test", ""), ("", "hello"),
    ("", ""), ("word", "word!"), ("same WORD", "same word"), ("abc", "abc extra"),
])
def test_cer_and_wer_match_jiwer(ref, hyp):
    ref_clean, hyp_clean = normalize(ref), normalize(hyp)
    assert cer(ref, hyp) == pytest.approx(jiwer.cer(ref_clean, hyp_clean))
    assert wer(ref, hyp) == pytest.approx(jiwer.wer(ref_clean, hyp_clean))


def test_pooled_rates_and_item_bootstrap():
    items = [
        ({"item_id": "one", "text": "a"}, ["b", "a"]),
        ({"item_id": "two", "text": "abc"}, [" abc "]),
    ]
    scores = summarize(items, seed=43, resamples=50)
    assert scores == summarize(items, seed=43, resamples=50)
    assert scores["responses"] == 3 and scores["clusters"] == 2
    assert scores["cer"]["estimate"] == pytest.approx(1 / 5)
    assert scores["wer"]["estimate"] == pytest.approx(1 / 3)
    assert scores["exact_match"]["estimate"] == pytest.approx(2 / 3)
    assert scores["cer"]["ci95"] is not None


def test_demo_is_blinded_and_distinguishes_blanks_from_missing(tmp_path):
    cfg = load_config()
    report = demo_transcriptions(cfg, tmp_path, 43)
    sources = report["by_source"].values()
    assert report["mode"] == "development" and not report["coverage_passed_for_ev02"]
    assert sum(source["items"] for source in sources) == 9
    assert sum(source["responses"] for source in sources) == 17
    assert sum(source["missing_readings_to_minimum"] for source in sources) == 1
    assert sum(source["submitted_blanks"] for source in sources) == 1
    study = tmp_path / "synthetic_study"
    public = study / "reader_bundle"
    html = (public / "index.html").read_text(encoding="utf-8")
    assert "item_0001" in html and "sample-generated" not in html and "answer_key" not in html
    assert len(list((public / "images").glob("*.png"))) == 9
    assert (tmp_path / "scores" / "transcription_report.md").is_file()
    responses = tmp_path / "synthetic_inputs" / "simulated_responses.csv"
    with pytest.raises(ValueError, match="duplicate response"):
        score_transcriptions([responses, responses], study / "private" / "answer_key.csv", cfg,
                             43, tmp_path / "duplicate")


def test_p5_held_out_generation_plan_is_seeded_and_excludes_target():
    words = [Word(f"{writer}-{i:02d}", Path(f"{writer}-{i:02d}.png"), writer, "ink", i != 0)
             for writer in ("001", "002") for i in range(12)]
    intended = ["letter"] * 5
    plan = generation_plan(words, intended, 43, 10)
    assert plan == generation_plan(list(reversed(words)), intended, 43, 10)
    assert plan != generation_plan(words, intended, 44, 10)
    assert len({target for _, _, _, target in plan.values()}) == len(intended)
    for text, writer, refs, target in plan.values():
        assert text == "letter" and len(set(refs)) == 10 and target not in refs
        assert all(ref.startswith(f"{writer}-") for ref in refs)


def test_p5_verifies_test_digest(iam_split):
    root, split, cfg = iam_split
    lock = split / "test_manifest_lock.json"
    train = split / "manifest_train.csv"
    protocol = {"split_hash": cfg["split_hash"]}
    train_words, test_words, digest, excluded = read_p5_words(root, cfg, protocol, lock, train)
    assert {word.writer for word in train_words}.isdisjoint(word.writer for word in test_words)
    assert digest == json.loads(lock.read_text())["sha256"] and excluded == 0

    test = split / "locked_test" / "manifest_test.csv"
    test.write_bytes(test.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="digest differs"):
        read_p5_words(root, cfg, protocol, lock, train)
