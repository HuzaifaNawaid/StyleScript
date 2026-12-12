# StyleScript Module 1 progress

## 2026-12-10 · K0 Colab bootstrap

**Status:** The first Colab bootstrap and checkout are verified. A fresh Colab GPU runtime in VS Code reused the Drive ZIP and extracted the IAM data successfully.

- [Module 1 notebook](../notebooks/01_module1.ipynb) starts with the K0 GPU check and Drive mount. It saves or reuses the IAM ZIP under `DRIVE_DIR/datasets`, extracts the archive to `/content/iam`, sets `IAM_ROOT` and prints a bounded relative tree. The default `DRIVE_DIR` is `MyDrive/StyleScript`, with separate checkpoint and output folders.
- [Synthetic tests](../tests/test_colab_bootstrap.py) cover empty notebook outputs, Python compilation, archive and extraction reuse, interrupted downloads, unexpected ZIP paths, existing local data and bounded tree output.
- Local `.\.venv\Scripts\pytest.exe -q`: **6 passed, 3 skipped**. The initial sandboxed run could not access Windows temporary directories. The same command passed when rerun with normal Windows file permissions.
- **Colab evidence:** Tesla T4, initial ZIP download to `/content/drive/MyDrive/StyleScript/datasets/iam-handwriting-word-database.zip`, successful extraction to `/content/iam` and `IAM_ROOT=/content/iam`. Drive checkpoint and output directories were reported. Confirmed two TXT paths in the bounded tree: `words_new.txt` and `iam_words/words.txt`. The image directory preview showed `iam_words/words/`.
- **Follow-up:** The project checkout was used for the M1-T1 inventory. The VS Code Colab run below verified fresh-runtime archive reuse.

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

**Status:** Implemented, locally tested and verified on Colab. See the 12 December run evidence below.

- [Manifest script](../data/build_manifest.py) uses the official labels, verified writer map and existing PNGs. It writes the eight SRS columns with portable paths, the unmodified label and a blank `split`. The script checks that PNGs decode and records unresolved or unreadable entries separately.
- Target eligibility uses the exact lowercase ASCII and configured length rule. Other decodable rows remain reference-only. The counts report includes target letter and length frequencies and retained segmentation-status counts.
- Local `.\.venv\Scripts\pytest.exe -q`: **19 passed, 3 skipped**. [Manifest tests](../tests/test_build_manifest.py) cover preservation, eligibility, CSV fields, duplicate IDs, missing inputs and unreadable PNGs.
- **Colab inputs:** `official_ascii/words.txt` and `outputs/m1-t2/writer_map.csv`. Keep all manifest artifacts in restricted Drive.

## 2026-12-12 · Single Module 1 notebook

- Consolidated the tested K0 cells and the workflow from Huzaifa's Colab export into [`notebooks/01_module1.ipynb`](../notebooks/01_module1.ipynb). The completed audit cells reuse their Drive evidence. The final task cell runs M1-T3.
- **VS Code evidence:** Tesla T4, all three Drive input checks `True`, cached IAM ZIP reused, local extraction complete and `IAM_ROOT=/content/iam`. The runtime restored the StyleScript checkout and both official metadata files.

## 2026-12-12 · M1-T3 Colab verification

**Status:** Colab manifest build complete. Counts verified from the saved notebook output.

- The input contained **115,320 PNGs**. The manifest retains **115,318 rows** from **657 writers**, with **81,956 target-eligible** and **33,362 reference-only** rows.
- **Two unreadable PNGs** were excluded and logged in `manifest_rejections.csv`. There were zero missing PNG IDs and zero malformed label rows.
- The input, retained and excluded totals reconcile. Target-word counts by length sum to the eligible row count, and the per-letter total matches the number of characters implied by the length counts.
- The Colab run saved `master_manifest.csv`, `manifest_counts.json` and `manifest_rejections.csv` under `MyDrive/StyleScript/outputs/m1-t3`. Keep these outputs in restricted Drive.
- **Next:** M1-T4 uses the pre-split master to evaluate writer eligibility, create the deterministic writer-wise 80/10/10 split, run T01 checks and lock the test manifest once. Start after Huzaifa's go-ahead.

## 2026-12-12 · M1-T4 writer split preparation

**Status:** Colab split, T01 and test-lock metadata verified.

- [Split script](../data/split_manifest.py) checks writer eligibility and uses the shared seed and largest-remainder rounding. It retains mixed-label reference rows and checks writer disjointness, split membership and distinct reference capacity before publishing.
- Train and validation manifests are available separately. The test CSV and split-assigned master go under `locked_test/` in restricted Drive. The lock record stores the test CSV digest. The report records the SRS split hash, aggregate counts and T01 evidence. Reruns read the saved lock metadata and do not reopen the locked CSVs.
- Local `.\.venv\Scripts\pytest.exe -q`: **24 passed, 3 skipped**. [Split tests](../tests/test_split_manifest.py) cover deterministic assignment, rounding, reference eligibility, missing files, writer overlap, digests and reuse of the lock.
- **Colab evidence:** 524 training, 66 validation and 65 test writers. The split assigned 115,004 rows after excluding 314 rows from two writers. Creation-time T01 passed and the lock matched the saved split report.
- Recorded the verified digest in `config.yaml`. The split and test lock are stored under `MyDrive/StyleScript/outputs/m1-t4`.

## M1-T5 · Preprocessing and S1 loader

**Status:** M1-T5 verified on Colab. S1, item-level T01 and the visual check passed.

- The loader checks the T4 train and validation digests, audits blank or unreadable crops, and samples ten distinct references from the same writer and split. Targets use the verified training-writer index when applicable. Evaluation keeps augmentation off and preserves absent writer indices.
- The notebook has one T5 run cell. It saves the 32-sample preview, the 20-long-word preview and the loader report in `MyDrive/StyleScript/outputs/m1-t5`.
- Local verification passed all 29 tests. A separate synthetic CLI run with two data-loader workers passed S1 and item-level T01 and saved both preview grids.
- **Colab evidence:** The T5 notebook cell ran from checkout `82208e3` and recorded the existing T4 split hash. It checked 94,692 train and 10,986 validation crops and excluded 109 train and 14 validation blanks. With two workers, the 256-sample CUDA loader benchmark measured **60.6 samples/second**. The training sampler yields 10,480 samples per epoch.
- **Visual review:** Reviewed the 32-word preview and the 20 long-word samples at the T5 canvas size. The long words generally remained readable. `research` and `sometimes` were harder to read. The sample showed no recurring crop or clipping issue that warrants changing the canvas before S2.
- **Next:** M1-T6 starts with the Reader S2 smoke test on 200 eligible real training words.

## M1-T6 · Reader S2 smoke test

**Status:** The real IAM Reader S2 smoke test and frozen gradient check passed on Colab.

- The CNN+CTC Reader uses 200 seeded training images selected after the verified T5 ink audit. S2 scores corpus CER on those same images. The smoke threshold is at most 2%. The gradient check uses the saved frozen Reader and verifies finite, nonzero gradients to its input.
- Local verification passed 33 tests. The end-to-end run on 200 synthetic images reached 0% fit CER and passed the frozen Reader gradient check. The Reader favors CTC blank in white columns without nearby ink to limit padding artifacts.
- **Colab evidence:** The Reader fit 200 eligible IAM training images on CUDA. At epoch 38, fit CER reached **1.44%** (12 character edits over 834 reference characters), below the 2% threshold. The frozen Reader input-gradient check also passed.
- The **M1-T6 · Reader S2 smoke test** notebook cell saves `s2_report.json` and `s2_best.pt` under `MyDrive/StyleScript/outputs/m1-t6-s2`. Review the real IAM S2 and gradient results before starting full validation training.

## M1-T6 · Full Reader training and resume

**Status:** Sixty full Reader epochs completed on Colab. Resume and the frozen gradient check passed. Best validation CER remains above the T6 target.

- The Reader trains with the writer-capped sampler and evaluates every usable target in the writer-disjoint validation split. The default budget is 15 total epochs. The lowest validation CER selects the best checkpoint.
- The cell starts epoch 1 in a separate process and reloads its model, optimizer, epoch and random states before continuing. Google Drive retains the latest three epoch checkpoints, `best.pt` and `reader_report.json` at `MyDrive/StyleScript/checkpoints/m1-t6-reader`.
- Local verification passed 35 tests. A separate synthetic CLI run resumed from epoch 1 and optimizer step 10, reached 0% CER on 35 synthetic validation images, and passed the frozen Reader gradient check.
- **Colab evidence:** Best validation CER was **26.09%** at epoch 14 over 7,793 eligible validation words. Epoch 15 scored 26.59%. The target is at most 20%. Resume restored epoch 1 at optimizer step 164 and advanced to epoch 2 at step 328. The frozen gradient check passed.
- **Continuation through epoch 30:** Best validation CER improved to **22.12%** at epoch 29. Epoch 30 scored 22.30%. Resume restored epoch 15 at step 2,460 and advanced to epoch 16 at step 2,624. The frozen gradient check passed again.
- **Continuation through epoch 45:** Best validation CER improved to **20.87%** at epoch 45 over the same 7,793 validation words. Resume restored epoch 30 at optimizer step 4,920 and advanced to epoch 31 at step 5,084. The frozen gradient check passed. The 20% CER threshold is still open.
- **Continuation through epoch 60:** Best validation CER was **20.29%** at epoch 47 over 7,793 validation words. Epoch 60 scored 20.68%. Resume restored epoch 45 at optimizer step 7,380 and advanced to epoch 46 at step 7,544. The frozen gradient check passed. The report still records `validation_cer_passed: false`.

## M1-T6 · Lower learning rate resume trial

**Status:** T6 passed on Colab in the separate lower-rate trial.

- Starts from the epoch 60 checkpoint at Adam step 9,840. Runs epochs 61–70 at learning rate 0.0003 and retains the optimizer history. The original run's best validation CER was 20.29%.
- The notebook's **M1-T6 · Lower learning rate resume trial** cell saves its own checkpoints and report under `MyDrive/StyleScript/checkpoints/m1-t6-reader-low-lr`. Its best CER covers the trial epochs.
- **Colab evidence:** Best validation CER was **18.53% at epoch 67** over 7,793 validation words. Resume restored epoch 60 at optimizer step 9,840 and advanced to epoch 61 at step 10,004. The frozen Reader gradient check passed. The selected Reader is `MyDrive/StyleScript/checkpoints/m1-t6-reader-low-lr/best.pt`.

## M1-T7 · Handwriting font baseline

**Status:** T7 passed. The Colab sample sheet and render counts were verified.

- Caveat, Kalam and Patrick Hand use the shared IAM word preprocessing. Seeded tilt, small vertical shifts and spacing produce reproducible word and line images. The output report records intended text, font and license digests, render seeds and fitted word widths.
- Local verification passed 39 tests. The three actual fonts and their OFL 1.1 files downloaded successfully. The renderer produced a sample sheet, nine lines and 27 grayscale 32 × 128 word images. The sample sheet was visually reviewed.
- **Colab evidence:** The run from checkout `2d68b3e` rendered all three fonts, nine lines and 27 word images at 32 × 128. The saved sheet showed all three lines under each font. The report and assets are under `MyDrive/StyleScript/outputs/m1-t7`.

## M1-T8 · Transcription scoring and P5 preparation

**Status:** T8's synthetic dry run passed on Colab. The real P5 study remains pending.

- The preparation script builds a source-blind reader bundle and a separate private key. The scorer reports corpus CER/WER, submitted blanks, missing readings, and bootstrap intervals. It also exports EV-03 training-vocabulary strata.
- Local verification passed 51 tests. The synthetic CLI scored nine items and 17 simulated responses. A separate synthetic P5 run verified the lock digest, 600 blinded items, 1,200 simulated readings and the EV-02 and EV-03 reports.
- **Colab evidence:** The saved report recorded `dry_run_passed: true`, nine synthetic items, 17 simulated readings, one submitted blank and one missing reading. The simulated generated, real and font groups scored CER/WER of **8.8%/50.0%**, **20.6%/50.0%** and **6.9%/40.0%**, respectively. The report is under `MyDrive/StyleScript/outputs/m1-t8-demo/scores`.
- **P5 pending:** Use the frozen Generator, the locked IAM test split and independent human readings to produce the real EV-02 and EV-03 evidence.
