# data/

Owner: Huzaifa (Module 1).

- `master_manifest.csv`: word_id, image_path, form_id, writer_id, text, text_len, is_target_eligible, split
- `manifest_train.csv`, `manifest_val.csv`, `manifest_test.csv` + hashes (test manifest is LOCKED once created)
- `writer_map.csv`: word, form, writer
- Kaggle supplies the IAM archive. Extract it to `/content/iam` in Colab and use `--root` or `IAM_ROOT` for data scripts. Keep the archive, IAM manifests and derived artifacts in restricted storage as described in the [SRS](../docs/StyleScript_SRS_v2_0.md).
