# StyleScript Module 1 progress

## 2026-12-10 · K0 Colab bootstrap

**Status:** The first real Colab bootstrap is verified. The code checkout and fresh-runtime archive reuse still need evidence.

- [Bootstrap notebook](../notebooks/00_colab_bootstrap.ipynb) checks GPU availability and mounts Drive. It saves or reuses the IAM ZIP under `DRIVE_DIR/datasets`, extracts the archive to `/content/iam`, sets `IAM_ROOT` and prints a bounded relative tree. The default `DRIVE_DIR` is `MyDrive/StyleScript`, with separate checkpoint and output folders.
- [Synthetic tests](../tests/test_colab_bootstrap.py) cover empty notebook outputs, Python compilation, archive and extraction reuse, interrupted downloads, unexpected ZIP paths, existing local data and bounded tree output.
- Local `.\.venv\Scripts\pytest.exe -q`: **6 passed, 3 skipped**. The initial sandboxed run could not access Windows temporary directories. The same command passed when rerun with normal Windows file permissions.
- **Colab evidence:** Tesla T4, initial ZIP download to `/content/drive/MyDrive/StyleScript/datasets/iam-handwriting-word-database.zip`, successful extraction to `/content/iam` and `IAM_ROOT=/content/iam`. Drive checkpoint and output directories were reported. Confirmed two TXT paths in the bounded tree: `words_new.txt` and `iam_words/words.txt`. The image directory preview showed `iam_words/words/`.
- **Follow-up:** Colab reported the project checkout as pending. Clone the branch with the audit code for M1-T1. Verify Drive ZIP reuse when running K0 in a fresh session.

## 2026-12-10 · M1-T1 DATA-01 inventory

**Status:** Inventory stage implemented and locally verified. Colab inventory output is needed to start the label audit.

- [Inventory script](../data/audit_iam.py) discovers PNGs, TXT files and potential mapping metadata under the provided IAM root. It reports the count against the original IAM reference figure, filename pattern results, duplicate stems, seeded paths and numbered TXT previews. It writes `dataset_inventory.json` to the selected output folder.
- [Synthetic tests](../tests/test_audit_iam.py) cover nested discovery, text previews, filename checks, deterministic examples, root selection and JSON output. Local `.\.venv\Scripts\pytest.exe -q`: **10 passed, 3 skipped**.
- **Huzaifa:** push the audit files and clone the updated branch to `/content/StyleScript`. Use the current Colab runtime to run `python -m data.audit_iam --root /content/iam --config config.yaml --out-dir /content/drive/MyDrive/StyleScript/outputs/m1-t1 --inventory-only` from that checkout. Share its summary, especially the PNG counts and both TXT previews.
- **Next:** use the real TXT evidence to select the label format, check image-to-label coverage, and prepare the seeded 20-pair spot check. The true writer count and writer mapping remain unverified.
