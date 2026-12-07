# data/

Owner: Huzaifa (Module 1).

- `master_manifest.csv`: word_id, image_path, form_id, writer_id, text, text_len, is_target_eligible, split
- `manifest_train.csv`, `manifest_val.csv`, `manifest_test.csv` + hashes (test manifest is LOCKED once created)
- `writer_map.csv`: word, form, writer
- Raw IAM images are NEVER committed. On Kaggle they live in /kaggle/input/iam-handwriting-word-database/.
