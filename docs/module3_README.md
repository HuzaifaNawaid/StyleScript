# Module 3: Style, Pipeline and Human Studies (Amaanullah)

SRS v2.1 Section 9.3. Settings live in the `# Module 3` block of `config.yaml`.

## Writer Check (M3-T2)

Smoke test S4 and full training run in Colab on the T4 split and the passing T5 folder, the same inputs as the Reader:

```bash
python -m models.writer_check --stage s4   --config config.yaml --manifest SPLIT/manifest_train.csv --t5-dir T5 --out-dir DRIVE/writer_check/s4
python -m models.writer_check --stage full --config config.yaml --manifest SPLIT/manifest_train.csv --t5-dir T5 --out-dir DRIVE/writer_check/full
```

`--out-dir` must be a restricted Drive folder. It receives `epoch-*.pt` (latest three), `best.pt`, `training_writer_index.json`, `writer_holdout.json` and `writer_check_report.json` with the checkpoint SHA-256, class count, chance level, class coverage, sample counts and holdout top-1. Rerunning the same command with a larger `--epochs` resumes from the latest epoch.

### Holdout: needs team approval (SRS 12.4)

`manifest_val.csv` has different writers from training, so Writer Check top-1 cannot be measured there. Top-1 is measured on a deterministic holdout carved from `manifest_train.csv` (`writer_holdout_enabled`, `writer_holdout_seed`, `writer_holdout_fraction`). It follows the SRS 7.4 rule: a writer with several forms has one whole form held out (the one closest to 10% of their words). A single-form writer has about 10% of their word IDs held out. Every class keeps fit words. IAM validation and test are untouched.

SRS v2.1 Section 7.4 describes this rule, but the team has not yet recorded approval in the Section 12.4 table. Until it does, treat the reported top-1 as provisional. Set `writer_holdout_enabled: false` to train without a holdout; the report then states that top-1 is undefined.
