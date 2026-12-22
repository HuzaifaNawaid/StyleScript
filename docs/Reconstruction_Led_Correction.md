# StyleScript reconstruction-led correction

The [Colab notebook](../notebooks/04_reconstruction_led_correction.ipynb) uses new directories under
`StyleScript_Module2/{outputs,checkpoints}/m2-t4-correction/`. The prior P3 run is an inference-only blind control.
The correction preserves the Generator, Style Encoder, Reader, Writer Check, Inspector, Word Cutter and
Page Builder interfaces. The SRS joint objective remains available as the warm-start control.

## Inputs and transfer

Open Colab with **auroveon@gmail.com**. The connection can read the Module 1 shared Drive
and the Module 3 Writer Check artifacts. Mount the corresponding folders at these paths.

| Input | Mounted path |
| --- | --- |
| IAM archive, T4 manifests and T5 audit | `MyDrive/StyleScript/{datasets,outputs}/` |
| Frozen Reader and report | `MyDrive/StyleScript/checkpoints/m1-t6-reader-low-lr/{best.pt,reader_report.json}` |
| Frozen Writer Check, report and writer index | `MyDrive/StyleScript_Module3/checkpoints/m3-t2-writer-check/full/{best.pt,writer_check_report.json,training_writer_index.json}` |
| Frozen blind control at epoch 19 | `MyDrive/StyleScript_Module2/checkpoints/m2-t4-joint-gan/seed50-p3-fresh-t4/best-validation.pt` |
| Transfer the epoch-842 S3 checkpoint here | `MyDrive/StyleScript_Module2/warmstarts/s3-global-residual-epoch842/best-validation.pt` |

From **zaid1999148@gmail.com**, download the S3
[best-validation.pt](https://drive.google.com/file/d/1yf0cYze0FiVYxekLY8v1_TXcwQgBD7qG/view)
under `MyDrive/StyleScript_Module2/checkpoints/m2-t3-s3/seed45-global-residual-200/`.
Copy that file into Auroveon’s warm-start path above or adjust `S3_CHECKPOINT` to an accessible mounted shortcut.
The checkpoint is **4,198,677 bytes**, epoch **842**, update **21,050**, validation L1 **0.20367051661014557**,
with SHA-256 `db3a729522d867de75ded4ecd255871635bf4ab1aaafc0e89cccf47205b42270`.
Its stored configuration and identity are sufficient. The checkout supplies `config.yaml`.
The verifier loads the actual Generator weights strictly, including the global residual and Text Encoder.
The reconstruction Adam state is never used.

The epoch-19 joint control is already in [Auroveon Drive](https://drive.google.com/file/d/1XXziAYjSTLASK3zcFulmYKac2DsrkhBf/view).
Its SHA-256 is `5989901b800c3af5c084bbc8f152ff31cf55b993dd21e728f04fc3af626edc6e`.
Preflight verifies the split and all frozen judge identities against the control and the shared inputs.
The locked test split stays closed.

## Run the diagnostic

1. Open the notebook from the published branch. Set `DEVICE = "cuda"` for a GPU run or `"cpu"` for CPU.
   Run sections **1–6**. The extraction marker reuses IAM within a runtime. Look at the CPU update-zero
   grid before enabling training. A new session must mount Drive and prepare its local IAM copy.
2. In section **7**, set `RUN_PRIMARY = True`. Both arms start from the same S3 Generator, fresh Style Encoder
   and Inspector, and empty Adam states. They use batch 32, seed 50, Adam 0.0002 with betas (0.5, 0.999),
   and matched deterministic data order and noise. A runs the original three objective weights of 1. B uses
   balanced L1 with equal weight on foreground and background at the S3 target threshold of 0.5 on
   `[-1, 1]`. B trains the Generator and Style Encoder and leaves the Inspector idle.
3. Each arm is capped at 60 rounds. The runner saves and measures every 20 rounds and prints progress
   every five rounds. A gross-collapse warning uses near-blank or severely reduced, left-concentrated
   foreground relative to each real word. If at least 90% of items show severe collapse in two
   consecutive snapshots, or at the final snapshot, the arm stops and is excluded from blind selection.
   Nonfinite losses or gradients also stop the arm. These automatic checks only reject gross failures.
4. In **8**, score independent transcriptions on the shuffled 24-word validation pilot per candidate.
   Real crops and epoch-19 generations are included as controls. Share only the numbered images and
   response template. Reviewers each enter the text they see and mark visible letter strokes `yes`/`no`.
   Both must score at least 18/24 exact and mark strokes on at least 18/24 for the candidate and real control.
   Reader CER remains a diagnostic and is not used to select checkpoints. A completed review is tied
   to the specific candidate checkpoint SHA-256.
5. In **9**, enable `RUN_FORKS` only if B passed. B0 keeps balanced L1. B1 adds adversarial loss
   at a fixed coefficient capped at 0.10 and calibrated to at most half the unweighted reconstruction
   gradient norm on a matching batch at fork entry. Both start with the same B model and Adam states and
   the same next sampled crops and noise. Each fork has at most 40 rounds. Set `REVIEW = "forks"`
   in section 8 to score the results. Examine recognizable strokes, style swaps and seed variation
   before selecting a continuation.

**Recovery.** Rerun 1–6 and the same enabled action with the original run name, training device and
stage settings. One run should be active in one runtime. After each block the checkpoint saves model
and optimizer states, absolute sampler cursor, weights, gradient calibration and counters.
An interrupted block is charged against the budget even if its checkpoint was never saved.
The next block starts at the last durable cursor using the remaining reservation. This can reduce
the useful updates after a disconnect. Training never edits the shared inputs or the historical GAN run.

## Continue and export

In section **10**, select a passing `PARENT_STAGE` and the `PARENT_REVIEW` that approved it.
Set a new `CONTINUATION_NAME` such as `continue-first`. Start with `CONTINUATION_UPDATES = 60`
or at most one sampler epoch of rounds. Both Adam states and the sampler cursor are carried forward.
Run each new stage through the same review before extending again.

- Use B or B0 with `ADD_OBJECTIVE = None` for reconstruction-led continuation. If only A passes, or
  an adversarial continuation repeatedly harms readability, `RECONSTRUCTION_ONLY = True` starts a
  reviewed, balanced-L1 stage while preserving the selected weights and optimizer history.
- When the adversarial fork passes, start from B1. Introduce `content` or `style` one at a time using
  `ADD_OBJECTIVE`. The new coefficient is capped at 0.25 for content or 0.05 for style, and at
  half the current reconstruction gradient at stage entry. Keep all other weights fixed throughout
  that stage. Compare against the previous approved parent and retain the parent if the new objective
  harms readability or style.
- If the correction fails, follow [SRS F2](StyleScript_SRS_v2_0.md#132-fallback-plans).
  First restrict to a small lowercase list of words up to six characters. Use the shortest
  subset whose real target strokes are clear. Train the same reference-conditioned Generator
  directly with balanced L1 and omit the Inspector. Start from S3 weights and reuse the pilot
  procedure with a documented smaller vocabulary. That protocol adjustment needs a separate
  F2 experiment. The notebook's reconstruction-only continuation already supports the current
  12-word list. If there is no independently readable held-out output by the deadline, show the
  verified pipeline and report the limited S3 stroke evidence explicitly.

In section **11**, inspect the held-out grids, then set `EXPORT_APPROVED_AFTER_STYLE_REVIEW = True`
for the selected review. The export is `stylescript_infer.pt` with only the two state dictionaries
plus `stylescript_infer.yaml`. [Module 3 inference contract](module3_README.md#inferpy-m3-t5)

Section **12** optionally runs the consented photo-to-page and PDF demo. Use a short prompt from the
reviewed vocabulary and a fresh output directory. The Word Cutter requires Tesseract with English
language data and RapidOCR. On Mint, install `tesseract-ocr` and `tesseract-ocr-eng` through apt
and install the repository Python requirements. For Colab, install those apt packages in the
runtime and install the pinned `rapidocr_onnxruntime` entry from `requirements.txt` if absent.
The optional photo demo can also run locally from the exported pair.

```bash
python infer.py --reference permitted-reference.png --text 'he was to be' \
  --out demo/page.png --seed 50 --ckpt EXPORT_FOLDER
```

## Remaining project work

| Item | Status |
| --- | --- |
| Data and Reader preflight | Available. CPU checks verify the original data identities and the selected Reader and Writer Check. |
| S3 checkpoint | Exact Drive file verified on CPU. Transfer into the execution account is pending. |
| Corrective objective stages, recovery, and export | Implemented. Real IAM training and the 24-item held-out update-zero check run in Colab. |
| Readable generation, held-out style and seed variation | Requires a passing candidate and human review. Use the saved fixed-text swaps and ten-seed grids. |
| Module 3/4 inference and document integration | Existing CLI plus section 12. CPU tests exercise the actual interfaces with synthetic weights and crops. A consented demo photo and selected readable checkpoint are still needed. |
| Human readability, realism and style match | Pilot pack and scoring implemented. Collect two independent responses. For formal evaluation, use [source-blind transcription](../data/README.md) and [Module 3 study assignments and style metrics](module3_README.md#human-studies-and-style-evaluation-m3-t7-m3-t8). |
| Final evaluation | Freeze chosen checkpoint, scope, text lists, raters, and metrics. Keep locked data closed until the authorized P5 protocol. |

The supervised stages, auxiliary reconstruction, gradient-based weight setting, stage-wise objective
introduction, and this extra visual selection gate are deviations from the original SRS §8.2 protocol.
Document these for the team. The 24-word pilot does not substitute for EV-02, G3 variation and style
requirements, or the authorized P5 evaluation. [SRS](StyleScript_SRS_v2_0.md)
