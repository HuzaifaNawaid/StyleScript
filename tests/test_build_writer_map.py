import csv
import json

from data.build_writer_map import build_writer_map, main


def test_writer_map_keeps_leading_zeros_and_shared_writer(tmp_path):
    images = tmp_path / "iam_words" / "words"
    images.mkdir(parents=True)
    (images / "a01-000u-00-00.png").touch()
    (images / "a01-001-00-03.PNG").touch()
    metadata = tmp_path / "forms.txt"
    metadata.write_text(
        "# form writer metadata\n\na01-000u 004 2 prt 7 5 52 36\na01-001 004 2 all\na01-002 011\n",
        encoding="utf-8",
    )

    rows, report = build_writer_map(tmp_path, metadata, 42)

    assert rows == [("a01-000u-00-00", "a01-000u", "004"), ("a01-001-00-03", "a01-001", "004")]
    assert report["source_form_count"] == 3
    assert report["source_verified_writer_count"] == 2
    assert report["coverage"]["mapped_form_count"] == 2
    assert report["coverage"]["mapped_writer_count"] == 1
    assert report["coverage"]["complete"] is True


def test_writer_map_reports_conflicts_missing_forms_and_duplicate_images(tmp_path):
    for name in ("a01-000u-00-00", "a01-001-00-00", "a01-002-00-00", "a01-003-00-00", "unexpected"):
        (tmp_path / f"{name}.png").touch()
    nested = tmp_path / "duplicate"
    nested.mkdir()
    (nested / "a01-003-00-00.png").touch()
    metadata = tmp_path / "forms.txt"
    metadata.write_text(
        "a01-000u 000\na01-000u 099\na01-002 001\na01-002 001\na01-003 002\nmalformed line\n",
        encoding="utf-8",
    )

    rows, report = build_writer_map(tmp_path, metadata, 42)

    assert rows == [("a01-002-00-00", "a01-002", "001")]
    assert report["duplicate_source_form_count"] == 2
    assert report["conflicting_source_form_count"] == 1
    assert report["malformed_source_row_count"] == 1
    assert report["coverage"]["png_without_verified_writer_count"] == 5
    assert report["coverage"]["missing_form_examples"] == ["a01-001"]
    assert report["coverage"]["exclusions_by_reason"] == {
        "conflicting_form_mapping": 1,
        "duplicate_png_id": 2,
        "missing_form_mapping": 1,
        "unrecognized_png_id": 1,
    }
    assert report["coverage"]["complete"] is False


def test_cli_publishes_complete_csv_and_reports_incomplete_rerun(tmp_path, monkeypatch):
    iam = tmp_path / "iam"
    iam.mkdir()
    (iam / "a01-000u-00-00.png").touch()
    (iam / "forms.txt").write_text("a01-000u 000\n", encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("seed: 42\n", encoding="utf-8")
    monkeypatch.setenv("IAM_ROOT", str(iam))
    out = tmp_path / "out"
    args = ["--mapping", "forms.txt", "--source", "A", "--config", str(config), "--out-dir", str(out)]

    main(args)
    output = out / "writer_map.csv"
    with output.open(encoding="utf-8", newline="") as stream:
        assert list(csv.DictReader(stream)) == [{"word": "a01-000u-00-00", "form": "a01-000u", "writer": "000"}]
    previous = output.read_bytes()

    (iam / "a01-001-00-00.png").touch()
    main(args)
    report = json.loads((out / "writer_mapping_report.json").read_text(encoding="utf-8"))
    assert report["coverage"]["complete"] is False
    assert report["writer_map_csv"] is None
    assert report["prior_writer_map_present"] is True
    assert output.read_bytes() == previous
