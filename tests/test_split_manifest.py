import csv
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import pytest

from data.build_manifest import MANIFEST_COLUMNS, write_csv
from data.split_manifest import ManifestRow, SplitSettings, build_splits, split_by_writer, verify_t01, writer_counts


CONFIG = {
    "seed": 42,
    "min_eligible_targets": 2,
    "min_reference_candidates": 2,
    "num_refs": 2,
    "max_len": 10,
    "split_ratio": [0.8, 0.1, 0.1],
}


def words_for_writer(writer: int, texts: list[str]) -> list[ManifestRow]:
    rows = []
    form = f"a01-{writer:03}"
    for index, text in enumerate(texts):
        word = f"{form}-00-{index:02}"
        rows.append(ManifestRow(
            word, f"words/{word}.png", form, f"{writer:03}", text, str(len(text)),
            "true" if text.isascii() and text.isalpha() and text.islower() else "false", "",
        ))
    return rows


def sample_rows() -> list[ManifestRow]:
    rows = [row for i in range(10) for row in words_for_writer(i, ["run", "day", "Mr."])]
    rows.extend(words_for_writer(100, ["go", "Mr.", "Stop"]))
    rows.extend(words_for_writer(101, ["go", "up"]))
    return rows


def write_presplit(root: Path, rows: list[ManifestRow]) -> Path:
    (root / "words").mkdir(parents=True)
    for row in rows:
        (root / row.image_path).touch()
    manifest = root / "presplit.csv"
    write_csv(manifest, MANIFEST_COLUMNS, rows)
    return manifest


def test_writer_rounding_breaks_largest_remainder_ties_in_split_order():
    ratios = (Fraction(4, 5), Fraction(1, 10), Fraction(1, 10))
    assert writer_counts(15, ratios) == [12, 2, 1]
    assert writer_counts(657, ratios) == [525, 66, 66]
    with pytest.raises(ValueError, match="all three splits"):
        writer_counts(3, ratios)


def test_t01_writer_splits_are_seeded_and_retain_mixed_label_references():
    settings = SplitSettings.from_config(CONFIG)
    rows = sample_rows()
    splits, exclusions = split_by_writer(rows, settings)
    assert split_by_writer(list(reversed(rows)), settings) == (splits, exclusions)
    assert exclusions == [
        ("100", 1, 2, 3, "too_few_targets"),
        ("101", 2, 1, 2, "too_few_reference_candidates"),
    ]
    assert [len({row.writer_id for row in values}) for values in splits.values()] == [8, 1, 1]
    assert [sum(row.text == "Mr." for row in values) for values in splits.values()] == [8, 1, 1]
    check = verify_t01(splits, settings)
    assert check["writer_disjoint"] is True
    assert check["writer_reference_witnesses_checked"] == 10
    assert check["targets_with_reference_capacity"] == 20

    leaked = [
        row._replace(
            split="train", form_id="a02-000", word_id=f"a02-000-00-{i:02}",
            image_path=f"words/a02-000-00-{i:02}.png",
        )
        for i, row in enumerate(splits["val"])
    ]
    with pytest.raises(ValueError, match="writer overlap"):
        verify_t01({**splits, "train": [*splits["train"], *leaked]}, settings)
    with pytest.raises(ValueError, match="sample thresholds"):
        verify_t01({**splits, "val": splits["val"][:2]}, settings)


def test_lock_hashes_and_rerun_use_metadata_without_opening_locked_manifests(tmp_path, monkeypatch):
    root = tmp_path / "iam"
    manifest = write_presplit(root, sample_rows())
    out = tmp_path / "splits"
    report = build_splits(root, manifest, out, CONFIG)

    lock = json.loads((out / "test_manifest_lock.json").read_text())
    test_path = out / lock["manifest"]
    assert lock["access"] == "P5 after approval"
    assert lock["sha256"] == sha256(test_path.read_bytes()).hexdigest()
    assert lock["sha256"] == report["split_csv_sha256"]["test"]
    lines = "".join(f"{key}:{report['split_csv_sha256'][key]}\n" for key in ("train", "val", "test"))
    assert report["split_hash"] == sha256(lines.encode("utf-8")).hexdigest()
    assert not (out / "master_manifest.csv").exists()
    with (out / "locked_test" / "master_manifest.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 30
    assert [row["word_id"] for row in rows] == sorted(row["word_id"] for row in rows)
    assert {row["split"] for row in rows} == {"train", "val", "test"}
    index = json.loads((out / "training_writer_index.json").read_text())
    assert index == {writer: i for i, writer in enumerate(sorted({row["writer_id"] for row in rows if row["split"] == "train"}))}
    assert report["excluded_rows"] == 5

    original_open = Path.open

    def guard_locked_read(path, *args, **kwargs):
        if path.is_relative_to(out / "locked_test"):
            pytest.fail("A rerun opened locked data.")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard_locked_read)
    assert build_splits(root, manifest, out, {**CONFIG, "split_hash": report["split_hash"]}) == report
    with pytest.raises(ValueError, match="already locked"):
        build_splits(root, manifest, out, {**CONFIG, "seed": 43})
    with pytest.raises(ValueError, match="M1-T3 pre-split master"):
        build_splits(root, out / "locked_test" / "master_manifest.csv", out, CONFIG)


def test_missing_png_rejects_presplit_input_before_lock(tmp_path):
    root = tmp_path / "iam"
    rows = sample_rows()
    manifest = write_presplit(root, rows)
    (root / rows[0].image_path).unlink()
    out = tmp_path / "splits"

    with pytest.raises(ValueError, match="PNG is missing"):
        build_splits(root, manifest, out, CONFIG)
    assert not out.exists()
