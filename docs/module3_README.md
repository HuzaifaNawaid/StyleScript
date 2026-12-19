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

## Style loss interface (M3-T3)

`L_style = writer_loss(fake, writer_idx)` after `load_frozen_writer_check(DRIVE/writer_check/full/best.pt)`: cross-entropy of the frozen Writer Check against the reference writer's training index. `tests/test_style_loss.py` checks that gradients reach the generated image, the Generator and the Style Encoder, and that the Writer Check gets none. It also runs on Zaid's real `Generator` once `models/generator.py` is merged (verified against `origin/zaid/module2`).

## infer.py (M3-T5)

```bash
python infer.py --reference photo.jpg --text "the quick brown fox" --out page.png --seed 7 --ckpt CKPT_DIR
python infer.py --reference photo.jpg --text-file text.txt          --out page.png --seed 7 --ckpt CKPT_DIR
```

Runs on CPU. It shows the intended-use notice and asks for consent (`--confirm-consent` skips the prompt). Then it validates the text, cuts 10 crops with Jalal's WordCutter, encodes the style once, generates each word with its own seed, lays out the page with Jalal's PageBuilder, and writes `page.png` plus `page.run.json`. The run record holds the seed, per-word seeds, checkpoint SHA-256, config hash, split hash and latency. It never stores the photo or its path. Errors exit with code 2 and a message for: missing or unreadable checkpoint, wrong tensor shape, failed segmentation, failed inference, rejected text and missing consent.

Checkpoint layout, proposed for Zaid's trainer to adopt: `CKPT_DIR/<infer_checkpoint_name>` is a `torch.save` dict with `style_encoder` (state dict) and, once integrated, `generator` (state dict).

Stubs until Zaid's code is merged, each a one-line swap in `infer.py`:
- `generate_word` calls `stub_generate_word` (plain printed text, not handwriting). The run record says `"generator": "stub"`.
- `parse_text` calls `stub_parse_text`, which has the same signature and FR-03 rules as `models.text_encoder.parse_text` on `zaid/module2`.

## Volunteer protocol (M3-T6)

- `studies/volunteer_instructions.md`: Appendix B sheet plus handling rules for the collector.
- `studies/consent_form.md`: Appendix B consent text.
- `studies/volunteer_log_template.csv`: rows V01 to V20, IDs only. Fill a copy in restricted storage, never in Git.

Each member collects 5 volunteers (20 total) by the end of P2. Photos are named by ID only, kept in restricted Drive, and used for testing and studies, never for training or tuning.

## Human studies and style evaluation (M3-T7, M3-T8)

- `evaluation/human_study.py`: realism stimulus rotation (each rater gets 4 R, 4 G and 4 B over 12 texts, every text rotating through all three types across raters, opaque page codes), style-match assignment (B/C randomised, 4 questions per rater), and analysis with counts and Wilson 95% intervals. Pilot raters and incomplete responses are excluded. Commands are in `studies/realism_form.md` and `studies/style_match_form.md`.
- `evaluation/style.py`: automatic style similarity built only from hand-crafted descriptors (stroke width, slant, ink tone, vertical ink profile, gradient-direction histogram), compared with cosine similarity in a two-choice setup that mirrors the human test. It also reports a split-half baseline on real writers, which shows whether the measure separates real writers at all. It uses neither the Writer Check nor the Style Encoder.
