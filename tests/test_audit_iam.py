import json

import pytest
from PIL import Image

from data.audit_iam import audit_dataset, main


def test_inventory_counts_images_and_reads_nested_text(tmp_path):
    nested = tmp_path / "iam_words" / "words"
    nested.mkdir(parents=True)
    (tmp_path / "words_new.txt").write_text("a01-000u-00-00 example\n", encoding="utf-8")
    (nested.parent / "words.txt").write_text("# Notes\n\nraw row here\n", encoding="utf-8")
    (nested / "a01-000u-00-00.png").touch()
    (nested.parent / "a01-000u-00-00.PNG").touch()
    (nested / "unexpected.png").touch()
    (nested / "forms.txt").touch()
    (nested / "example.xml").touch()

    report = audit_dataset(tmp_path, {"seed": 42})

    assert report["png_count"] == 3
    assert report["difference_from_original_word_count"] == 3 - 115_320
    assert report["png_names_matching_iam_pattern"] == 2
    assert report["png_names_outside_pattern"] == 1
    assert report["unmatched_name_examples"] == ["iam_words/words/unexpected.png"]
    assert report["form_ids_in_matching_names"] == 1
    assert report["duplicate_png_stem_examples"] == ["a01-000u-00-00"]
    assert report["txt_count"] == 3
    previews = {item["path"]: item for item in report["txt_previews"]}
    assert previews["iam_words/words.txt"]["first_lines"][0] == {"line": 1, "text": "# Notes"}
    assert previews["iam_words/words.txt"]["first_non_comment_lines"] == [
        {"line": 3, "text": "raw row here"}
    ]
    assert report["forms_txt_and_xml_candidates"] == [
        "iam_words/words/example.xml",
        "iam_words/words/forms.txt",
    ]
    assert report["writer_mapping"] == "unverified"


def test_inventory_examples_are_seeded(tmp_path):
    for i in range(12):
        (tmp_path / f"a01-000u-00-{i:02}.png").touch()

    first = audit_dataset(tmp_path, {"seed": 42})["seeded_png_examples"]
    assert len(set(first)) == 5
    assert first == audit_dataset(tmp_path, {"seed": 42})["seeded_png_examples"]
    assert first != audit_dataset(tmp_path, {"seed": 9})["seeded_png_examples"]


def test_cli_uses_env_root_and_explicit_root_takes_precedence(tmp_path, monkeypatch, capsys):
    iam = tmp_path / "iam"
    iam.mkdir()
    (iam / "a01-000u-00-00.png").touch()
    config = tmp_path / "config.yaml"
    config.write_text("seed: 42\n", encoding="utf-8")
    monkeypatch.setenv("IAM_ROOT", str(iam))
    out_dir = tmp_path / "out"
    arguments = ["--config", str(config), "--out-dir", str(out_dir), "--inventory-only"]

    main(arguments)
    report_path = out_dir / "dataset_inventory.json"
    assert json.loads(report_path.read_text(encoding="utf-8"))["png_count"] == 1
    assert "Inventory saved to" in capsys.readouterr().out

    main([*arguments, "--root", str(tmp_path)])
    assert json.loads(report_path.read_text(encoding="utf-8"))["root"] == str(tmp_path.resolve())


def test_cli_requires_dataset_root(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("IAM_ROOT", raising=False)
    with pytest.raises(SystemExit, match="2"):
        main(["--config", "config.yaml", "--out-dir", str(tmp_path), "--inventory-only"])
    assert "Pass --root or set IAM_ROOT" in capsys.readouterr().err


def test_label_audit_preserves_transcriptions_and_reports_coverage(tmp_path):
    for i in range(4):
        (tmp_path / f"a01-000u-00-{i:02}.png").touch()
    words = tmp_path / "words.txt"
    words.write_text(
        "# format: a01-000u-00-00 ok 154 1 408 768 27 51 AT A\n"
        "a01-000u-00-00 ok 154 408 768 27 51 NPT New  York\n"
        "a01-000u-00-01 err 154 408 768 27 51 NPT Mr.\n"
        "a01-000u-00-02 ok 154 408 768 27 51 VB go\n"
        "a01-000u-00-02 ok 154 408 768 27 51 VB stop\n"
        "a01-000u-00-04 ok 154 408 768 27 51 AT A\n"
        "a01-000u-00-06 ok 154 408 missing 27 51 VB broken\n",
        encoding="utf-8",
    )
    other = tmp_path / "words_new.txt"
    other.write_text(
        words.read_text(encoding="utf-8").replace("New  York", "New York")
        .replace("a01-000u-00-01 err", "a01-000u-00-01 ok")
        .replace("a01-000u-00-04", "a01-000u-00-05"),
        encoding="utf-8",
    )

    report = audit_dataset(tmp_path, {"seed": 42}, labels=words, compare_labels=other)["label_audit"]

    assert report["source"]["malformed_row_count"] == 1
    assert report["source"]["malformed_examples"][0]["line"] == 7
    assert report["source"]["duplicate_label_id_count"] == 1
    assert report["source"]["conflicting_label_id_count"] == 1
    assert report["coverage"] == {
        "png_with_unique_label_count": 2,
        "png_missing_label_count": 1,
        "png_with_ambiguous_join_count": 1,
        "label_ids_without_png_count": 1,
        "missing_label_id_examples": ["a01-000u-00-03"],
        "label_ids_without_png_examples": ["a01-000u-00-04"],
    }
    comparison = report["comparison"]
    assert comparison["byte_identical"] is False
    assert comparison["source_only_id_count"] == comparison["comparison_only_id_count"] == 1
    assert comparison["shared_ambiguous_id_count"] == 1
    assert comparison["different_text_count"] == comparison["different_status_count"] == 1
    assert {item["text"]: item["status"] for item in report["spot_check"]} == {
        "New  York": "ok",
        "Mr.": "err",
    }


def test_full_cli_writes_seeded_grid_and_detects_identical_files(tmp_path, capsys):
    iam = tmp_path / "iam"
    iam.mkdir()
    word_ids = [f"a01-000u-00-{i:02}" for i in range(24)]
    with Image.new("L", (64, 16), "white") as word:
        for word_id in word_ids:
            word.save(iam / f"{word_id}.png")

    text = "".join(f"{word_id} ok 154 408 768 27 51 AT The\n" for word_id in word_ids)
    for name in ("words.txt", "words_new.txt"):
        (iam / name).write_text(text, encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("seed: 42\n", encoding="utf-8")
    output = tmp_path / "out"
    main([
        "--root", str(iam), "--config", str(config), "--out-dir", str(output),
        "--labels", "words.txt", "--compare-labels", "words_new.txt",
    ])

    report = json.loads((output / "dataset_label_audit.json").read_text(encoding="utf-8"))["label_audit"]
    assert report["comparison"]["byte_identical"] is True
    assert report["coverage"]["png_with_unique_label_count"] == 24
    assert len({entry["word_id"] for entry in report["spot_check"]}) == 20
    repeated_audit = audit_dataset(iam, {"seed": 42}, labels=iam / "words.txt")
    assert report["spot_check"] == repeated_audit["label_audit"]["spot_check"]
    assert report["spot_check_unreadable"] == []
    with Image.open(output / "spot_check.png") as grid:
        assert grid.format == "PNG"
        assert grid.size == (1200, 660)
    assert "Spot-check grid saved to" in capsys.readouterr().out


def test_label_join_accepts_iam_rows_with_and_without_component_count(tmp_path):
    (tmp_path / "a01-000u-00-00.png").touch()
    (tmp_path / "a01-000u-00-01.png").touch()
    (tmp_path / "official.txt").write_text(
        "a01-000u-00-00 ok 154 1 408 768 27 51 CD 123\n"
        "a01-000u-00-01 err 154 507 766 213 48 NN New  York\n",
        encoding="utf-8",
    )
    (tmp_path / "mirror.txt").write_text(
        "a01-000u-00-00 ok 154 408 768 27 51 CD 123\n"
        "a01-000u-00-01 err 154 507 766 213 48 NN New  York\n",
        encoding="utf-8",
    )

    audit = audit_dataset(
        tmp_path, {"seed": 42}, labels=tmp_path / "official.txt", compare_labels=tmp_path / "mirror.txt"
    )["label_audit"]

    assert audit["source"]["rows_with_component_count"] == 1
    assert audit["source"]["malformed_row_count"] == 0
    assert audit["comparison"]["different_text_count"] == 0
    assert {pair["text"] for pair in audit["spot_check"]} == {"123", "New  York"}
