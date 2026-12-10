import json

import pytest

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
