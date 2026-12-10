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

**Status:** Real mirror audit complete. DATA-01 acceptance remains open because both mirror TXT files cover only 38.64% of PNGs. The spot-check tally and Zaid's review are pending.

- [Label audit](../data/audit_iam.py) reads the observed eight metadata fields and preserves the remaining transcription. It compares the TXT files by SHA-256 and label content, checks the PNG-to-label join, reports malformed and ambiguous rows, and prepares a seeded 20-pair image grid. The grid preserves the sampled image and shows the original transcription and segmentation status.
- Local `.\.venv\Scripts\pytest.exe -q`: **12 passed, 3 skipped**. Tests cover differing and identical TXT files, label preservation, missing and ambiguous joins, and deterministic grid export.
- **Real audit:** 44,564 of 115,320 PNGs have a unique label and 70,756 lack one. There are zero ambiguous joins or label IDs without a PNG. The two TXT files share all 44,564 parsed IDs, transcriptions and segmentation statuses. The nested TXT has one incomplete row, while the top-level TXT has zero malformed rows. Of the matching labels, 38,305 are marked `ok` and 6,259 are marked `err`.
- **Visual evidence:** all 20 sampled PNGs opened. Huzaifa reported reviewing all 20 pairs. Record the number confirmed to match and any exception IDs before signing off.
- **Next:** obtain the original IAM 3.0 ASCII metadata and verify the transcriptions against the same mirror PNGs. Keep both mirror TXT files as audit evidence. Send the one-page DATA-01 summary to Zaid for review after updating coverage and the spot-check tally.

## 2026-12-10 · M1-T2 source A preparation

- The original IAM 3.0 dataset record lists an `ascii.tar` metadata bundle (7.8 MB). Fetch it through the [authorized IAM 3.0 deposit](https://zenodo.org/records/19003721) and verify the `forms.txt` and `words.txt` member paths. Keep the bundle in restricted Drive storage.
- **Colab evidence:** Huzaifa reported extracting both files to `/content/iam/official_ascii`. Re-audit the official transcriptions against the same image archive and record ID coverage and any disagreements before selecting the label source.

## 2026-12-10 · M1-T2 source A writer join

**Status:** Official writer join implemented and locally verified. Real Colab results are pending for both the official label audit and writer coverage.

- [Writer-map script](../data/build_writer_map.py) reads form and writer IDs from official `forms.txt`, preserves writer IDs as strings and joins the form IDs to existing PNG names. It records metadata conflicts and malformed rows, missing forms and duplicate image IDs. It writes the report for every run and publishes `writer_map.csv` only when coverage is complete.
- [Label audit](../data/audit_iam.py) handles IAM data rows with or without the component-count field. Both word layouts preserve the original transcription and are tested against each other.
- Local `.\.venv\Scripts\pytest.exe -q`: **16 passed, 3 skipped**. Added synthetic tests for shared writers, leading zeros, missing and conflicting mappings, incomplete rerun behavior and both word layouts.
- **Huzaifa:** run the official `words.txt` audit against `/content/iam` with `words_new.txt` as comparison and save it under `outputs/m1-t1-official`. Run source A with `--mapping official_ascii/forms.txt --source A` and save it under `outputs/m1-t2`. Share both coverage blocks and the official label comparison. The DATA-01 visual tally and Zaid’s review remain pending.
