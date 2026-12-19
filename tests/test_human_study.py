from collections import Counter, defaultdict
from pathlib import Path

import pytest

from data.loader import load_config
from evaluation.human_study import (
    analyze_realism, analyze_style, realism_assignments, realism_key, style_assignments, wilson_interval,
)


TEXTS = [f"T{number:02d}" for number in range(1, 13)]


@pytest.fixture
def cfg():
    return load_config(Path(__file__).resolve().parents[1] / "config.yaml")


def test_wilson_interval_known_values(cfg):
    low, high = wilson_interval(8, 10, cfg["study_wilson_z"])
    assert low == pytest.approx(0.4902, abs=1e-4) and high == pytest.approx(0.9433, abs=1e-4)
    assert wilson_interval(0, 80, cfg["study_wilson_z"])[0] == pytest.approx(0.0)
    assert wilson_interval(80, 80, cfg["study_wilson_z"])[1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        wilson_interval(1, 0, cfg["study_wilson_z"])


def test_realism_rotation(cfg):
    rows = realism_assignments(TEXTS, 6, cfg["study_seed"], cfg["realism_pages_per_type"])
    key = {row["code"]: (row["text_id"], row["type"]) for row in realism_key(TEXTS, cfg["study_seed"])}
    by_rater = defaultdict(list)
    for row in rows:
        by_rater[row["rater_id"]].append(key[row["code"]])
    assert len(by_rater) == 6
    types_per_text = defaultdict(set)
    for pages in by_rater.values():
        assert len(pages) == 12 and sorted(text for text, _ in pages) == TEXTS
        assert Counter(kind for _, kind in pages) == {"R": 4, "G": 4, "B": 4}
        for text, kind in pages:
            types_per_text[text].add(kind)
    assert all(kinds == {"R", "G", "B"} for kinds in types_per_text.values())
    assert by_rater["R01"] != by_rater["R04"]
    assert rows == realism_assignments(TEXTS, 6, cfg["study_seed"], cfg["realism_pages_per_type"])
    assert not any(kind in row["code"] for row in rows for kind in ("-R", "-G", "-B"))
    with pytest.raises(ValueError, match="exactly 12"):
        realism_assignments(TEXTS[:11], 6, cfg["study_seed"], 4)


def realism_responses(cfg, raters, human_rates):
    rows = realism_assignments(TEXTS, raters, cfg["study_seed"], 4)
    types = {row["code"]: row["type"] for row in realism_key(TEXTS, cfg["study_seed"])}
    seen = Counter()
    responses = []
    for row in rows:
        kind = types[row["code"]]
        seen[(row["rater_id"], kind)] += 1
        human = seen[(row["rater_id"], kind)] <= human_rates[kind]
        responses.append({"rater_id": row["rater_id"], "item": row["code"], "answer": "Human" if human else "Computer"})
    return responses, realism_key(TEXTS, cfg["study_seed"])


def test_analyze_realism_counts_intervals_and_pilot(cfg):
    responses, key = realism_responses(cfg, 21, {"R": 3, "G": 2, "B": 1})
    responses = [row for row in responses if not (row["rater_id"] == "R21" and row["item"] == responses[-1]["item"])]
    result = analyze_realism(responses, key, cfg, pilot_raters=["R01"])
    assert result["completed_raters"] == 19 and result["incomplete_raters"] == 1
    assert result["ratings"] == 19 * 12 and not result["enough_raters"]
    assert result["judged_human"]["R"]["percent"] == pytest.approx(75)
    assert result["judged_human"]["G"]["count"] == 38 and result["judged_human"]["G"]["total"] == 76
    assert result["gap_g_minus_b_points"] == pytest.approx(25)
    assert result["minimum_pass"] and result["clear_pass"]
    low, high = result["judged_human"]["G"]["ci95_low_percent"], result["judged_human"]["G"]["ci95_high_percent"]
    assert low < 50 < high


def questions(count):
    return [{"question_id": f"Q{n}", "real": f"real{n}.png", "match": f"match{n}.png", "other": f"other{n}.png"}
            for n in range(count)]


def test_style_assignments_randomize_position(cfg):
    rows = style_assignments(questions(8), 20, cfg["study_seed"], cfg["style_questions_per_rater"])
    assert Counter(row["rater_id"] for row in rows) == {f"S{n:02d}": 4 for n in range(1, 21)}
    assert {row["correct"] for row in rows} == {"B", "C"}
    for row in rows:
        number = row["question_id"][1:]
        assert row[f"image_{row['correct'].lower()}"] == f"match{number}.png"
    per_rater = defaultdict(set)
    for row in rows:
        per_rater[row["rater_id"]].add(row["question_id"])
    assert all(len(ids) == 4 for ids in per_rater.values())


def test_analyze_style(cfg):
    assignments = style_assignments(questions(8), 20, cfg["study_seed"], 4)
    responses = [{"rater_id": row["rater_id"], "item": row["question_id"],
                  "answer": row["correct"] if row["position"] <= 3 else ("B" if row["correct"] == "C" else "C")}
                 for row in assignments]
    result = analyze_style(responses, assignments, cfg)
    assert result["completed_raters"] == 20 and result["ratings"] == 80
    assert result["correct"]["percent"] == pytest.approx(75) and result["passed"]
    assert result["chance_percent"] == 50.0
    with pytest.raises(ValueError, match="B or C"):
        analyze_style([{**responses[0], "answer": "A"}], assignments, cfg)
