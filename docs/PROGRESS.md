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

**Status:** The mirror audit found partial label coverage. The later official-label run resolved the coverage gap. The official-grid tally and Zaid's review remain open.

- [Label audit](../data/audit_iam.py) reads the observed eight metadata fields and preserves the remaining transcription. It compares the TXT files by SHA-256 and label content, checks the PNG-to-label join, reports malformed and ambiguous rows, and prepares a seeded 20-pair image grid. The grid preserves the sampled image and shows the original transcription and segmentation status.
- Local `.\.venv\Scripts\pytest.exe -q`: **12 passed, 3 skipped**. Tests cover differing and identical TXT files, label preservation, missing and ambiguous joins, and deterministic grid export.
- **Real audit:** 44,564 of 115,320 PNGs have a unique label and 70,756 lack one. There are zero ambiguous joins or label IDs without a PNG. The two TXT files share all 44,564 parsed IDs, transcriptions and segmentation statuses. The nested TXT has one incomplete row, while the top-level TXT has zero malformed rows. Of the matching labels, 38,305 are marked `ok` and 6,259 are marked `err`.
- **Visual evidence:** all 20 sampled PNGs opened. Huzaifa reported reviewing all 20 pairs. Record the number confirmed to match and any exception IDs before signing off.
- **Resolution:** the official IAM 3.0 label audit below verified coverage against the same mirror PNGs. Keep both mirror TXT files as evidence of the original coverage gap.

## 2026-12-10 · M1-T2 source A preparation

- The original IAM 3.0 dataset record lists an `ascii.tar` metadata bundle (7.8 MB). Fetch it through the [authorized IAM 3.0 deposit](https://zenodo.org/records/19003721) and verify the `forms.txt` and `words.txt` member paths. Keep the bundle in restricted Drive storage.
- **Colab evidence:** Huzaifa reported extracting both files to `/content/iam/official_ascii`. Re-audit the official transcriptions against the same image archive and record ID coverage and any disagreements before selecting the label source.

## 2026-12-10 · M1-T2 source A writer join

**Status:** Verified on Colab. Source A maps all 115,320 PNGs through 1,539 forms to 657 writer IDs. Zero missing forms, excluded PNGs or unresolved mappings. The report marked coverage complete.

- [Writer-map script](../data/build_writer_map.py) reads form and writer IDs from official `forms.txt`, preserves writer IDs as strings and joins the form IDs to existing PNG names. It records metadata conflicts and malformed rows, missing forms and duplicate image IDs. It writes the report for every run and publishes `writer_map.csv` only when coverage is complete.
- [Label audit](../data/audit_iam.py) handles IAM data rows with or without the component-count field. Both word layouts preserve the original transcription and are tested against each other.
- Local `.\.venv\Scripts\pytest.exe -q`: **16 passed, 3 skipped**. Added synthetic tests for shared writers, leading zeros, missing and conflicting mappings, incomplete rerun behavior and both word layouts.
- **Accepted mapping input for M1-T3:** the source A run published `MyDrive/StyleScript/outputs/m1-t2/writer_map.csv`. Retain its `writer_mapping_report.json` alongside it in restricted Drive storage. The join does not require fallback source B, C or F1.

## 2026-12-10 · M1-T1 official label coverage and M1-T3 handoff

**Status:** Official label coverage and visual spot check verified on Colab. Zaid's DATA-01 review remains pending.

- `official_ascii/words.txt` provided one unique label for each of the 115,320 PNGs, with zero missing labels, ambiguous joins or label IDs without an image. It supplied the 70,756 labels missing from the mirror. All 44,564 shared transcripts and segmentation flags matched `words_new.txt`.
- The official report and grid are in `MyDrive/StyleScript/outputs/m1-t1-official`. Huzaifa confirmed all **20/20** official captions matched on visual inspection.

## 2026-12-10 · M1-T3 pre-split master manifest

**Status:** Implemented and locally verified after Huzaifa's go-ahead. Real Colab manifest and rejection counts are pending.

- [Manifest script](../data/build_manifest.py) uses the official labels, verified writer map and existing PNGs. It writes the eight SRS columns with portable paths, the unmodified label and a blank `split`. The script checks that PNGs decode and records unresolved or unreadable entries separately.
- Target eligibility uses the exact lowercase ASCII and configured length rule. Other decodable rows remain reference-only. The counts report includes target letter and length frequencies and retained segmentation-status counts.
- Local `.\.venv\Scripts\pytest.exe -q`: **19 passed, 3 skipped**. [Manifest tests](../tests/test_build_manifest.py) cover preservation, eligibility, CSV fields, duplicate IDs, missing inputs and unreadable PNGs.
- **Huzaifa:** run M1-T3 in Colab using `official_ascii/words.txt` and `outputs/m1-t2/writer_map.csv`. Share the row, eligibility and rejection counts in `manifest_counts.json`. Keep all manifest artifacts in restricted Drive.
- **Next:** verify real manifest counts and any exclusions, then proceed to M1-T4 writer splits and the test lock after approval.
