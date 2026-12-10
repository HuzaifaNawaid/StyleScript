# StyleScript Module 1 progress

## 2026-12-10 · K0 Colab bootstrap

**Status:** The first Colab bootstrap and checkout are verified. Fresh-runtime archive reuse still needs evidence.

- [Bootstrap notebook](../notebooks/00_colab_bootstrap.ipynb) checks GPU availability and mounts Drive. It saves or reuses the IAM ZIP under `DRIVE_DIR/datasets`, extracts the archive to `/content/iam`, sets `IAM_ROOT` and prints a bounded relative tree. The default `DRIVE_DIR` is `MyDrive/StyleScript`, with separate checkpoint and output folders.
- [Synthetic tests](../tests/test_colab_bootstrap.py) cover empty notebook outputs, Python compilation, archive and extraction reuse, interrupted downloads, unexpected ZIP paths, existing local data and bounded tree output.
- Local `.\.venv\Scripts\pytest.exe -q`: **6 passed, 3 skipped**. The initial sandboxed run could not access Windows temporary directories. The same command passed when rerun with normal Windows file permissions.
- **Colab evidence:** Tesla T4, initial ZIP download to `/content/drive/MyDrive/StyleScript/datasets/iam-handwriting-word-database.zip`, successful extraction to `/content/iam` and `IAM_ROOT=/content/iam`. Drive checkpoint and output directories were reported. Confirmed two TXT paths in the bounded tree: `words_new.txt` and `iam_words/words.txt`. The image directory preview showed `iam_words/words/`.
- **Follow-up:** The project checkout was subsequently used for the M1-T1 inventory. Verify Drive ZIP reuse when running K0 in a fresh session.

## 2026-12-10 · M1-T1 DATA-01 inventory

**Status:** Inventory verified on the extracted Colab archive.

- [Inventory script](../data/audit_iam.py) discovers PNGs, TXT files and potential mapping metadata under the provided IAM root. It reports the count against the original IAM reference figure, filename pattern results, duplicate stems, seeded paths and numbered TXT previews. It writes `dataset_inventory.json` to the selected output folder.
- [Synthetic tests](../tests/test_audit_iam.py) cover nested discovery, text previews, filename checks, deterministic examples, root selection and JSON output. Local `.\.venv\Scripts\pytest.exe -q`: **10 passed, 3 skipped**.
- **Colab evidence:** all 115,320 PNGs match the checked IAM filename pattern. There are 1,539 observed form IDs, zero duplicate PNG stems, and two TXT files. The two supplied previews match, including the sample rows from lines 19–23. No `forms.txt` or XML candidates were found. The true writer count and writer mapping remain unverified.

## 2026-12-10 · M1-T1 DATA-01 label coverage and spot check

**Status:** Implemented and locally verified. Real coverage and visual spot-check results are pending.

- [Label audit](../data/audit_iam.py) reads the observed eight metadata fields and preserves the remaining transcription. It compares the TXT files by SHA-256 and label content, checks the PNG-to-label join, reports malformed and ambiguous rows, and prepares a seeded 20-pair image grid. The grid preserves the sampled image and shows the original transcription and segmentation status.
- Local `.\.venv\Scripts\pytest.exe -q`: **12 passed, 3 skipped**. Tests cover differing and identical TXT files, label preservation, missing and ambiguous joins, and deterministic grid export.
- **Huzaifa:** use the updated Colab checkout to run the full audit with `--labels iam_words/words.txt --compare-labels words_new.txt` and the existing root, config and output folder. Share the `coverage` and `comparison` blocks. Review `spot_check.png` and report how many of the 20 captions match, with IDs for any issues.
- **Next:** record the real label and spot-check results for Zaid’s DATA-01 review. Then proceed to M1-T2 writer mapping.
