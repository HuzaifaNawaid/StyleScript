# data/

Owner: Huzaifa (Module 1).

- `master_manifest.csv`: word_id, image_path, form_id, writer_id, text, text_len, is_target_eligible, split
- `manifest_train.csv`, `manifest_val.csv` and `locked_test/manifest_test.csv` with recorded hashes
- `writer_map.csv`: word, form, writer
- Kaggle supplies the IAM archive. Extract it to `/content/iam` in Colab and use `--root` or `IAM_ROOT` for data scripts. Keep the archive, IAM manifests and derived artifacts in restricted storage as described in the [SRS](../docs/StyleScript_SRS_v2_0.md).

## Reproduce the data audit and writer mapping

Run these Python modules from the StyleScript checkout when K0 is ready and the official IAM metadata is staged as `official_ascii/words.txt` and `official_ascii/forms.txt` inside the IAM root. Supply a restricted output directory for each run.

```text
python -m data.audit_iam --root ROOT --config config.yaml --out-dir AUDIT_DIR --labels official_ascii/words.txt --compare-labels words_new.txt
python -m data.build_writer_map --root ROOT --config config.yaml --mapping official_ascii/forms.txt --source A --out-dir MAPPING_DIR
```

The official audit saves `dataset_label_audit.json` and `spot_check.png`. The writer join saves `writer_mapping_report.json` and publishes `writer_map.csv` when coverage is complete. Use the official labels and the verified mapping as inputs to M1-T3. [Execution progress](../docs/PROGRESS.md)

## Build the pre-split master manifest

```text
python -m data.build_manifest --root ROOT --config config.yaml --labels official_ascii/words.txt --writer-map VERIFIED_WRITER_MAP --out-dir MANIFEST_DIR
```

The command saves `master_manifest.csv`, `manifest_rejections.csv` and `manifest_counts.json` in the restricted output folder. It leaves all `split` values empty for M1-T4.

## Create the writer-wise split and test lock

```text
python -m data.split_manifest --root ROOT --config config.yaml --manifest PRESPLIT_MASTER --out-dir SPLIT_DIR
```

Use the M1-T3 master as input. The split command checks thresholds and T01, writes train and validation manifests, and puts the test manifest and split-assigned master in `locked_test/`. The same-input rerun uses the stored report and lock metadata without reading the locked CSVs. `writer_exclusions.csv` records exclusion reasons. `training_writer_index.json` maps the sorted training writer IDs to contiguous indices.

Review the aggregate `split_report.json` and record its `split_hash` in the shared config. Use the train and validation CSVs for development. Keep the test CSV and split-assigned master in restricted storage until the authorized P5 evaluation.

## M1-T5 preprocessing and S1 loader check

In the [Module 1 notebook](../notebooks/01_module1.ipynb), run the existing checkout cell after pushing the T5 code. Then run **M1-T5 · Preprocessing and S1 loader check**. The same S1 check can run from the checkout:

```text
python -m data.smoke_loader --root ROOT --config config.yaml --manifest SPLIT_DIR/manifest_train.csv --out-dir S1_DIR
```

The audit checks the saved train and validation CSV digests, counts blank or unreadable images, and uses valid images for the dataset. `loader_report.json` records S1, item-level T01, and measured loading throughput. Review `s1_preview.png` and `long_words_preview.png` for legibility at the model's 32 × 128 resolution. The first run scans both unlocked splits. Later runs reuse the ink audit for the same IAM root and split.

## M1-T6 Reader S2 smoke test

After the verified S1 run, use the existing checkout cell to update the Colab code. Then run **M1-T6 · Reader S2 smoke test** in the Module 1 notebook. The CLI takes the T4 training CSV and the directory containing the passing T5 report and ink audit.

```text
python -m models.reader --root ROOT --config config.yaml --manifest SPLIT_DIR/manifest_train.csv --t5-dir S1_DIR --out-dir S2_DIR
```

S2 fits 200 seeded eligible training words and measures corpus CER on those same images. The smoke target is at most 2% fit CER. `s2_report.json` also records whether finite, nonzero gradients reached the input of the frozen Reader. The S2 checkpoint and report are saved together. Review both checks before beginning full Reader training.

## M1-T6 full Reader training

Run **M1-T6 · Full Reader training and resume** after the verified S2 result and a Colab checkout update. The Reader starts with fresh weights, learns words from the train split using the writer-capped sampler, and scores every usable validation target each epoch. If it reads `cot` for `cat`, count one character edit out of three. Validation CER is the total number of character edits divided by the total reference characters across the validation split.

The cell runs epoch 1 in one process, then starts a second process from the saved epoch checkpoint. It keeps the latest three epochs and the lowest-validation-CER `best.pt` in `MyDrive/StyleScript/checkpoints/m1-t6-reader`. After a runtime interruption, restore Drive and IAM, then run the same full training cell to resume. The default budget is 15 total epochs.

```text
python -m models.reader --stage full --root ROOT --config config.yaml --manifest SPLIT_DIR/manifest_train.csv --val-manifest SPLIT_DIR/manifest_val.csv --t5-dir S1_DIR --s2-dir S2_DIR --out-dir READER_DIR --epochs 1
python -m models.reader --stage full --root ROOT --config config.yaml --manifest SPLIT_DIR/manifest_train.csv --val-manifest SPLIT_DIR/manifest_val.csv --t5-dir S1_DIR --s2-dir S2_DIR --out-dir READER_DIR --resume-checkpoint READER_DIR/epoch-00001.pt
```

Review `best_val_cer`, `validation_cer_passed`, `resume_verified` and `t03_gradient_passed` in the report before T7. The validation CER target is at most 20%. Use `load_frozen_reader(best_checkpoint, device=...)` to load the best model for downstream integration.

### Lower learning rate resume trial

After updating the Colab checkout, run **M1-T6 · Lower learning rate resume trial**. This continues from epoch 60 for ten more epochs at 0.0003 while retaining the model and Adam history. It saves trial checkpoints and `reader_report.json` in `MyDrive/StyleScript/checkpoints/m1-t6-reader-low-lr`. The trial report's best validation CER covers epochs 61 onward and lists the original run's best CER for comparison. Rerunning the cell resumes from the latest trial checkpoint.

```text
python -m models.reader --stage full --root ROOT --config config.yaml --manifest SPLIT_DIR/manifest_train.csv --val-manifest SPLIT_DIR/manifest_val.csv --t5-dir S1_DIR --s2-dir S2_DIR --out-dir TRIAL_DIR --resume-checkpoint READER_DIR/epoch-00060.pt --resume-learning-rate 0.0003 --epochs 70
```

## M1-T7 handwriting font baseline

After updating the Colab checkout, run **M1-T7 · Handwriting font baseline**. It downloads Caveat, Kalam and Patrick Hand with their SIL Open Font License 1.1 files. Rendered images can be shared. Keep each font's copyright and license notice with redistributed copies of the font. [Caveat license](https://github.com/google/fonts/blob/main/ofl/caveat/OFL.txt) · [Kalam license](https://github.com/google/fonts/blob/main/ofl/kalam/OFL.txt) · [Patrick Hand license](https://github.com/google/fonts/blob/main/ofl/patrickhand/OFL.txt)

The default text produces a preview with all three fonts. For a specific comparison, pass `--text-file` with the same intended text to render. Each exported word uses the shared IAM 32 × 128 canvas. The line images compose the individual word crops. `font_report.json` records the text, seeds, font hashes, and fitted word widths for the Page Builder.

```text
python -m baseline.render_font --config config.yaml --fonts-dir FONT_DIR --out-dir T7_DIR --seed 43 --download-default-fonts
```

## M1-T8 transcription scoring dry run

Update the Colab checkout and run **M1-T8 · Transcription scoring dry run**. It builds a reader bundle with nine synthetic images and scores simulated replies. The demo distinguishes a submitted blank from an omitted reading and reports corpus CER, WER, sample counts and 95% intervals. Its files go to `MyDrive/StyleScript/outputs/m1-t8-demo`.

```text
python -m evaluation.demo_transcriptions --config config.yaml --out-dir DEMO_DIR --seed 43
```

## Prepare and score the P5 transcription study

Before T4's locked test manifest is opened for P5, record the frozen Generator checkpoint and a UTF-8 text list of 200 intended words, one eligible lowercase word per line. The protocol JSON records `authorized_by` (Huzaifa), `checkpoint_id`, `split_hash`, `seed`, `per_source` (200), `intended_texts_sha256`, `iam_selection` (`sorted-word-id-seeded-by-source-v1`), `ev02_generated_cer_target` (0.30), `bootstrap_seed` and `bootstrap_resamples`. Use the locked inputs during the authorized P5 window. The scorer bootstraps items for EV-02 and writers for EV-03.

```text
python -m evaluation.prepare_transcriptions --config config.yaml --root ROOT --protocol PROTOCOL_JSON --intended-texts WORDS_TXT --lock SPLIT_DIR/test_manifest_lock.json --train-manifest SPLIT_DIR/manifest_train.csv --plan-generated PRIVATE_PLAN_CSV
```

The plan verifies the lock digest and assigns ten same-writer references to each intended word. Generate word images with the frozen Generator using that plan. Prepare font word images with the T7 renderer. Create a catalog with columns `source,sample_id,image_path,text,writer_id,reference_word_ids,target_word_id`. Copy the generated rows' metadata from the private plan and use `generated` as the source. For `font` rows, leave the last three fields empty. Image paths are relative to the catalog. P5 chooses the real IAM word images directly from the locked split using the fixed seed.

```text
python -m evaluation.prepare_transcriptions --config config.yaml --root ROOT --catalog CATALOG_CSV --protocol PROTOCOL_JSON --intended-texts WORDS_TXT --lock SPLIT_DIR/test_manifest_lock.json --train-manifest SPLIT_DIR/manifest_train.csv --seed SELECTION_SEED --per-source 200 --out-dir NEW_STUDY_DIR
python -m evaluation.score_transcriptions --config config.yaml --responses READER_1_CSV --responses READER_2_CSV --key STUDY_DIR/private/answer_key.csv --seed BOOTSTRAP_SEED --resamples BOOTSTRAP_RESAMPLES --out-dir PRIVATE_SCORES_DIR
```

Give readers the `reader_bundle` directory. The form displays one image at a time in seeded order, saves submitted readings, and exports a CSV using the assigned reader ID. Keep the private key, protocol, and responses in restricted storage. Pass `--responses` once per submitted CSV. EV-02 coverage requires 200 items per source and two distinct readers per item. EV-03 reports CER and exact match for held-out items grouped by training-vocabulary membership.
