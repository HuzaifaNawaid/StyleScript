import csv
import json

import pytest
from PIL import Image

from data.build_manifest import MANIFEST_COLUMNS, build_master_manifest, main, read_writer_map


def write_iam_inputs(root, labels, writer_ids):
    label_path = root / "words.txt"
    label_path.write_text(
        "".join(f"{word_id} {status} 154 408 768 27 51 NN {text}\n" for word_id, status, text in labels),
        encoding="utf-8",
    )
    writer_map = root / "writer_map.csv"
    writer_map.write_text(
        "word,form,writer\n"
        + "".join(f"{word_id},{word_id.rsplit('-', 2)[0]},{writer_id}\n" for word_id, writer_id in writer_ids),
        encoding="utf-8",
    )
    return label_path, writer_map


def save_pngs(directory, word_ids):
    directory.mkdir(parents=True, exist_ok=True)
    with Image.new("L", (32, 16), 255) as image:
        for word in word_ids:
            image.save(directory / f"{word}.png")


def test_cli_preserves_text_and_marks_only_exact_ascii_targets(tmp_path, monkeypatch):
    iam = tmp_path / "iam"
    texts = ["a", "abcdefghij", "That", "don't", "New  York", "abcdefghijk", "café", "ab ", "work"]
    word_ids = [f"a01-000u-00-{i:02}" for i in range(len(texts))]
    save_pngs(iam / "iam_words" / "words" / "a01", reversed(word_ids))
    labels, writers = write_iam_inputs(
        iam,
        [(word, "err" if text == "work" else "ok", text) for word, text in zip(word_ids, texts)],
        [(word, "004") for word in word_ids],
    )
    config = tmp_path / "config.yaml"
    config.write_text("max_len: 10\n", encoding="utf-8")
    out = tmp_path / "out"
    monkeypatch.setenv("IAM_ROOT", str(iam))

    main([
        "--config", str(config), "--labels", labels.name, "--writer-map", str(writers),
        "--out-dir", str(out),
    ])

    manifest = out / "master_manifest.csv"
    assert b"\r\n" not in manifest.read_bytes()
    with manifest.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == MANIFEST_COLUMNS
        rows = list(reader)
    assert [row["word_id"] for row in rows] == word_ids
    assert [row["text"] for row in rows] == texts
    assert [row["text_len"] for row in rows] == [str(len(text)) for text in texts]
    assert [row["text"] for row in rows if row["is_target_eligible"] == "true"] == ["a", "abcdefghij", "work"]
    assert all(row["writer_id"] == "004" and row["split"] == "" for row in rows)
    assert all(row["image_path"] == f"iam_words/words/a01/{row['word_id']}.png" for row in rows)
    assert all((iam / row["image_path"]).is_file() for row in rows)

    counts = json.loads((out / "manifest_counts.json").read_text(encoding="utf-8"))
    assert counts["manifest_row_count"] == 9
    assert counts["target_eligible_count"] == 3
    assert counts["reference_only_count"] == 6
    assert counts["target_letter_counts"]["a"] == 2
    assert counts["target_length_counts"]["10"] == 1
    assert counts["retained_segmentation_status_counts"]["err"] == 1
    assert (out / "manifest_rejections.csv").read_text() == "word_id,image_path,reason\n"


def test_manifest_reports_missing_ambiguous_and_unreadable_inputs(tmp_path):
    word_ids = [f"a01-000u-00-{i:02}" for i in range(7)]
    kept, no_writer, duplicate_label, bad_image, duplicate_png, no_label, no_png = word_ids
    save_pngs(tmp_path / "images", [kept, no_writer, duplicate_label, duplicate_png, no_label, "bad_id"])
    save_pngs(tmp_path / "second", [duplicate_png])
    (tmp_path / "images" / f"{bad_image}.png").write_bytes(b"not a PNG")
    labels, writers = write_iam_inputs(
        tmp_path,
        [(word, "ok", "word") for word in word_ids if word != no_label]
        + [(duplicate_label, "ok", "another")],
        [(word, "000") for word in word_ids if word != no_writer],
    )

    rows, rejected, counts = build_master_manifest(tmp_path, labels, writers, 10)

    assert [row[0] for row in rows] == [kept]
    assert counts["png_count"] == 8
    assert counts["rejected_png_count"] == 7
    assert counts["missing_png_id_count"] == 1
    assert counts["rejections_by_reason"] == {
        "ambiguous_label": 1,
        "duplicate_png_id": 2,
        "invalid_word_id": 1,
        "missing_label": 1,
        "missing_png": 1,
        "missing_writer_mapping": 1,
        "unreadable_png": 1,
    }
    assert (no_png, "", "missing_png") in rejected


def test_writer_map_rejects_mismatched_form_ids(tmp_path):
    mapping = tmp_path / "writer_map.csv"
    mapping.write_text("word,form,writer\na01-000u-00-00,a01-001,000\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid word, form or writer ID"):
        read_writer_map(mapping)
