# data/

Owner: Huzaifa (Module 1).

- `master_manifest.csv`: word_id, image_path, form_id, writer_id, text, text_len, is_target_eligible, split
- `manifest_train.csv`, `manifest_val.csv`, `manifest_test.csv` + hashes (test manifest is LOCKED once created)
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
