# StyleScript — Module 1 Data and Reader

StyleScript generates handwritten word images from text and examples of a writer's style. Module 1 prepares the IAM handwriting data, trains the Reader that checks word readability, and supplies the font baseline and transcription tools.

**Module owner:** Huzaifa Nawaid · **Training environment:** Google Colab GPU

## What Module 1 provides

| Component | Purpose |
| --- | --- |
| [IAM data pipeline](data/README.md) | Audits source labels and writer IDs, builds the manifests, and creates a writer-disjoint train, validation and test split. |
| [Dataset loader](data/loader.py) | Supplies a target image, 10 same-writer reference crops, text IDs, length, mask and training writer index. Word images use a grayscale `1 × 32 × 128` canvas normalized to `[-1, 1]`. |
| [Reader Check](models/reader.py) | Uses a CNN with CTC to read word images. The frozen Reader can provide a readability loss to the Generator while preserving gradients to generated images. |
| [Font baseline](baseline/render_font.py) | Renders seeded word and line samples with Caveat, Kalam and Patrick Hand using the same word preprocessing. |
| [Transcription evaluation](evaluation) | Packages images for source-blind reading and scores character error rate (CER), word error rate (WER), and response coverage. |

## Run in Google Colab

1. Open [the Module 1 notebook](notebooks/01_module1.ipynb) and select a GPU runtime. Set the repo branch and Drive root in the config cell before checkout.
2. Mount Drive and run the archive setup. The notebook extracts IAM under `/content/iam`. A saved Drive ZIP can be reused from `MyDrive/StyleScript/datasets/iam-handwriting-word-database.zip`. The official `ascii.tar` metadata is used when rebuilding the label audit and writer mapping. [Official IAM database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database) · [Kaggle word-image mirror](https://www.kaggle.com/datasets/nibinv23/iam-handwriting-word-database)
3. Run **Update Colab checkout from GitHub** after pushing code changes or starting a fresh runtime.
4. For a new data run, follow the notebook from the label and writer checks through the T4 split, then run the T5 loader check. For an existing verified run, reuse the saved Drive artifacts.
5. Run Reader S2 first and check its fit CER and gradient result before full Reader training. For a fresh full run, verify validation CER and checkpoint resume before the font baseline and transcription dry run.

Each stage's commands, inputs and outputs are documented in the [data README](data/README.md).

## Verified results

| Stage | Result |
| --- | --- |
| Label and writer audit | 115,320 source word images matched to official labels and writer IDs across 1,539 forms and 657 writers. |
| Master and writer-wise split | 115,318 rows in the pre-split master and 115,004 assigned rows after writer eligibility checks. Train, validation and test contain 524, 66 and 65 writers respectively. T01 passed and the test manifest was locked. |
| Loader smoke test | S1 and item-level T01 passed. The preview included 20 long words for checking legibility after resizing. |
| Reader S2 and full validation | S2 reached **1.44% fit CER** on 200 training words. The selected Reader reached **18.53% validation CER** at epoch 67 on 7,793 held-out words. Checkpoint resume and frozen Reader input gradients passed. |
| Font baseline | Three fonts rendered nine lines and 27 word images. |
| Transcription dry run | The Colab run scored 9 synthetic items and 17 simulated readings, with blanks and missing readings counted separately. |

The real P5 transcription study remains pending. It uses the frozen Generator, the locked IAM test split and independent human readings. See the [progress log](docs/PROGRESS.md) for the run evidence and [Module 1 roadmap](docs/Module1_Huzaifa_Roadmap_EN.md) for phase requirements.

## Handoff to Module 2

Use the repository code and shared configuration with these files from the private `StyleScript/` Drive folder.

| Path under the shared Drive folder | Artifact |
| --- | --- |
| `outputs/m1-t4/` | `manifest_train.csv`, `manifest_val.csv`, `training_writer_index.json`, `split_report.json`, and `test_manifest_lock.json` |
| `outputs/m1-t5/ink_audit.json` | Image exclusions for train and validation |
| `checkpoints/m1-t6-reader-low-lr/` | Selected `best.pt` and its `reader_report.json` |
| `outputs/m1-t7/` | Font sample sheet, word and line images, and font provenance |

Start with a loader batch and check that the Reader loss is finite and produces an image gradient. During Generator training, load the selected checkpoint with `load_frozen_reader` and call `reader.reader_loss(generated_images, ids, lengths)` with gradient tracking enabled.

## Local tests

```text
python -m pip install -r requirements.txt
python -m pytest -q tests
```

The recorded local suite result is **51 passed**. It uses synthetic fixtures and runs on CPU.

## Data and attribution

IAM data is provided for non-commercial research. This repository holds source code, documentation and a clean notebook. Keep the IAM archive, real manifests and previews, checkpoints, and study material in restricted storage. Keep the locked test manifests for the P5 evaluation window.
