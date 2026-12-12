import json
from pathlib import Path
from zipfile import ZipFile

import pytest


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "01_module1.ipynb"


@pytest.fixture
def notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


@pytest.fixture
def archive_helpers(notebook):
    helpers = next(cell for cell in notebook["cells"] if cell["id"] == "archive-functions")
    namespace = {"Path": Path}
    exec(compile("".join(helpers["source"]), NOTEBOOK.name, "exec"), namespace)
    return namespace


def test_notebook_has_runnable_cells(notebook):
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["accelerator"] == "GPU"
    cell_ids = [cell["id"] for cell in notebook["cells"]]
    assert len(cell_ids) == len(set(cell_ids))
    assert {
        "gpu-drive", "checkout", "official-ascii", "master-manifest",
        "writer-splits", "m1-t5-loader", "m1-t6-s2-reader", "m1-t6-full-reader", "m1-t6-lower-rate-reader",
        "m1-t7-font-baseline", "m1-t8-transcription-demo",
    } <= set(cell_ids)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"{NOTEBOOK.name}:{cell['id']}", "exec")


def test_notebook_reuses_completed_drive_outputs(notebook, tmp_path):
    helpers = next(cell for cell in notebook["cells"] if cell["id"] == "cli-helpers")
    project = tmp_path / "checkout"
    iam = tmp_path / "iam"
    namespace = {"PROJECT_DIR": project, "IAM_DIR": iam}
    exec(compile("".join(helpers["source"]), NOTEBOOK.name, "exec"), namespace)
    calls = []

    def record_command(arguments, *, cwd):
        calls.append((arguments[1:], cwd))

    namespace["run_command"] = record_command
    report = tmp_path / "writer_mapping_report.json"
    mapping = tmp_path / "writer_map.csv"
    report.touch()
    mapping.touch()

    namespace["run_iam"]("data.build_writer_map", reuse=(report, mapping))
    assert calls == []

    namespace["run_iam"]("data.build_writer_map", reuse=(report, tmp_path / "missing.csv"))
    assert calls == [
        (["-m", "data.build_writer_map", "--root", str(iam), "--config", "config.yaml"], project)
    ]


def test_archive_is_downloaded_once_and_extraction_reused(tmp_path, archive_helpers):
    archive = tmp_path / "iam.zip"
    data_dir = tmp_path / "iam"
    downloads = []

    def download(staging):
        downloads.append(staging)
        with ZipFile(staging / "sample.zip", "w") as bundle:
            bundle.writestr("labels.txt", "sample")
            bundle.writestr("nested/sample.png", b"synthetic")

    assert archive_helpers["ensure_archive"](archive, download) == "downloaded"
    assert archive_helpers["ensure_archive"](archive, download) == "reused"
    assert len(downloads) == 1
    assert downloads[0].exists() is False
    assert archive_helpers["extract_iam"](archive, data_dir) == "extracted"
    assert archive_helpers["extract_iam"](archive, data_dir) == "reused existing extraction"
    assert (data_dir / "labels.txt").read_text() == "sample"
    assert (data_dir / "nested" / "sample.png").read_bytes() == b"synthetic"
    assert archive_helpers["extract_iam"](archive, tmp_path / "fresh-runtime") == "extracted"


def test_incomplete_download_leaves_no_cache(tmp_path, archive_helpers):
    archive = tmp_path / "iam.zip"

    def failed_download(staging):
        (staging / "partial.zip").write_bytes(b"partial")
        raise RuntimeError("download interrupted")

    with pytest.raises(RuntimeError, match="download interrupted"):
        archive_helpers["ensure_archive"](archive, failed_download)
    assert list(tmp_path.iterdir()) == []


def test_extraction_rejects_unexpected_paths(tmp_path, archive_helpers):
    archive = tmp_path / "iam.zip"
    data_dir = tmp_path / "iam"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("../outside.txt", "unexpected")

    with pytest.raises(ValueError, match="Unexpected ZIP entry"):
        archive_helpers["extract_iam"](archive, data_dir)
    assert not data_dir.exists()
    assert list(tmp_path.iterdir()) == [archive]


def test_existing_data_directory_is_preserved(tmp_path, archive_helpers):
    archive = tmp_path / "iam.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("labels.txt", "sample")
    data_dir = tmp_path / "iam"
    data_dir.mkdir()
    original = data_dir / "keep.txt"
    original.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError, match="already exists"):
        archive_helpers["extract_iam"](archive, data_dir)
    assert list(data_dir.iterdir()) == [original]
    assert original.read_text(encoding="utf-8") == "keep"


def test_tree_shows_top_level_entries_first_and_limits_output(tmp_path, archive_helpers, capsys):
    (tmp_path / "words").mkdir()
    (tmp_path / "words" / "sample.png").touch()
    (tmp_path / "labels.txt").touch()
    (tmp_path / ".stylescript-iam-ready").touch()

    archive_helpers["print_tree"](tmp_path, max_entries=2)
    assert capsys.readouterr().out.splitlines()[1:] == [
        "  labels.txt",
        "  words/",
        "Tree preview capped at 2 entries.",
    ]
