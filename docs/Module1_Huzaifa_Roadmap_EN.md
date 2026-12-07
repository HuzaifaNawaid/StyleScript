# Module 1 Roadmap: Data and Reader (Huzaifa Nawaid)

**Project:** StyleScript (AI Lab CSL 411, BSE-5B, Fall 2026) | **Source:** SRS v2.0 (Sections 6, 7, 8, 9.1, 10, 11, 12)
**Owner:** Huzaifa Nawaid (02-131242-090) | **Reviewer:** Zaid | **You review:** Jalal (Module 4)
**Planned effort:** 10.5 points (data pipeline 3, Reader Check 5, evaluation tools 2.5)
**Repo:** https://github.com/HuzaifaNawaid/StyleScript

> If this file and the SRS disagree, the SRS wins. Any change to shapes, image size, word length, dataset or targets needs approval from all 4 members (SRS 12.4).

---

## 0. What this module is (one minute)

| Your role | What you deliver | To whom |
|---|---|---|
| **Data owner** | Clean, correctly labelled, leak-free data, plus loader and manifests | The whole team |
| **Owner of the Reader Check** | A frozen CNN+CTC network that checks whether a generated image really says the word that was typed | Zaid (for the training loss) |
| **Evaluation tools** | CER/WER, font baseline, transcription sheets | All evaluation work |

**Example:** the user types "hello", the Generator draws an image, and the Reader reads it. If it reads "hallo", the text loss (`L_text`) is high and the Generator learns to fix it.

**Dependency:** Zaid, Amaanullah and Jalal all wait for your loader. **The loader (M1-T5) is your top priority.**

---

## 1. Where each kind of work runs

| Work | Where | Why |
|---|---|---|
| Writing code (`.py` files), tests, Git | **Antigravity IDE (laptop)** | Editor, coding agent, Git |
| Viewing the dataset, audit, preprocessing runs, Reader training | **Kaggle Notebook** | The IAM dataset is attached there, free GPU |
| Small tests (shapes, CER function, split logic) | Laptop (`.venv`, CPU) | No dataset needed, fake data is enough |

Flow: `write in Antigravity -> push to GitHub -> git clone/pull in Kaggle -> run -> small output files (manifests) back into the repo`.

**Never in Git:** raw images, checkpoints (`*.pt`), volunteer photos, tokens.
Kaggle's working folder resets after a session. Save checkpoints to a Kaggle Dataset or Drive (SRS 8.4).

---

## 2. Timeline at a glance

| Phase | Your work | Exit criteria (SRS 12.1) | Tasks |
|---|---|---|---|
| **P0** Setup + dataset gate | Setup, audit, writer mapping | Repo and env ready, DATA-01 complete, writer mapping solved or F1 approved | Setup, M1-T1, M1-T2 |
| **P1** Contracts + smoke tests | Manifest, splits, loader, Reader overfit | S1 and S2 pass, 20 real 8 to 10 letter words checked for legibility | M1-T3, T4, T5, start of T6 |
| **P2** Component validation | Bring the Reader to target CER | Real validation CER <= 20% (EV-09) | M1-T6, M1-T7 |
| **P3** Joint training + gate G3 | Support Zaid, CER on generated words | G3 criteria (CER on generated <= 50%) | Support |
| **P4** Full training + integration | Frozen Reader checkpoint, freeze protocol | Checkpoint chosen, evaluation protocol frozen | Support |
| **P5** Evaluation + report | Transcription, CER/WER, font baseline results | EV-02, EV-03, T08 complete | M1-T8 + studies |

Planning unit: about one week per phase. **The order and gates are fixed, not the dates.**
At the end of P1, recalibrate the effort estimates using your real hours (effort log).

---

## PHASE 0: Setup and dataset gate

### 0.1 Local setup (30 min)
Give the Antigravity agent `StyleScript_Setup_Agent_Instructions.md`. Result: folders, `.gitignore`, `config.yaml`, stubs, `.venv`, and `pytest -q` (all skipped).

Your files:
```
data/loader.py   models/reader.py   baseline/render_font.py
evaluation/metrics.py   tests/test_data.py   config.yaml   notebooks/
```
After setup, connect Git for the first time: link the repo `HuzaifaNawaid/StyleScript`, create branch `huzaifa/module1-data`, make the first commit and push. Check `git status` first: no images or checkpoints staged.

### 0.2 M1-T1: Dataset audit (DATA-01) [KAGGLE]
**Goal:** find out what the dataset really contains before writing any training code.

**Steps:**
1. Open kaggle.com/datasets/nibinv23/iam-handwriting-word-database, click **New Notebook**. Settings: Internet ON (needed for git clone), GPU ON.
2. Cells (one per row of SRS 7.2):
   ```python
   import glob, os, random
   root = "/kaggle/input/iam-handwriting-word-database"
   print(os.listdir(root))
   pngs = glob.glob(f"{root}/iam_words/**/*.png", recursive=True)
   print(len(pngs), "PNGs (expected about 115,320)")
   print(open(f"{root}/words_new.txt").read()[:1500])   # understand the columns
   ```
3. Check the filename pattern: IAM format is `form-line-word`, for example `a01-000u-00-00` (form = `a01-000u`).
4. Identify the second TXT file.
5. **Spot check:** plot 20 random image and label pairs and verify each label by eye.
6. Write down the licence: Kaggle says "Unknown", original IAM is non-commercial research only.
7. Kaggle's folder preview may show "empty" while the summary says 115k PNGs. Confirm the real count in the notebook.

**Done when:** a one-page audit report with every row of SRS 7.2 filled in, reviewed by Zaid.
**Evidence (SRS 11.2):** audit report and writer map.

### 0.3 M1-T2: Writer mapping [KAGGLE + web]
**Goal:** know the **writer ID** of every word. This is the riskiest task.

**Why it matters:** there are 1,539 pages (forms) but only 657 writers. **Form ID is not Writer ID.** Splitting by form would put the same person's handwriting in both train and test (leakage), and the Writer Check could not be trained honestly.

**Paths, in order:**

| Path | What to do | Watch out for |
|---|---|---|
| **A** | Official IAM `ascii/forms.txt` (form to writer). Free registration on the official site, retry download | The site did not load for the team: try another time or network |
| **B** | Published writer-labelled word lists (FragNet writer identification), filenames like `000-a01-107u-00-01-We.png` (first part = writer ID) | Third-party. Check how many of our images they cover. Use only the word-to-writer mapping, **not** their train/test split |
| **C** | Another IAM copy that includes the `ascii` folder | Verify counts and a few images. **Never mix two copies** |
| **F1** | If A to C all fail: treat each **form as a pseudo-writer**, for training only | **Needs approval from all four members.** IAM-internal results then cannot claim unseen writers; those claims move to the volunteers |

**Output:** `writer_map.csv` (word, form, writer).
**Done when:** every kept image has a writer ID, or F1 is approved and recorded.

### Phase 0 exit checklist
- [ ] Repo, `.venv`, `config.yaml` ready
- [ ] Audit report approved by Zaid
- [ ] Writer mapping solved or F1 formally agreed

---

## PHASE 1: Contracts and smoke tests

### 1.1 M1-T3: Master manifest [KAGGLE]
Parse the labels and create `master_manifest.csv` with columns:

`word_id, image_path, form_id, writer_id, text, text_len, is_target_eligible, split`

**Rule (DATA-02):** `is_target_eligible = True` only when the label is **exactly 1 to 10 lowercase letters a-z** (regex `^[a-z]{1,10}$`).

| Label | Eligible? |
|---|---|
| `hello` | Yes |
| `Hello`, `don't`, `2024`, `a-b`, `extraordinary` (13 letters) | No |

**Never change a label.** Lowercasing "Hello" so it passes the filter is wrong (a common mistake).
**Done when:** no missing files; a table of letter and word-length counts is ready.

### 1.2 M1-T4: Splits and leakage test T01 [KAGGLE + LOCAL]
- **Writer-wise split 80/10/10** (train/val/test) with a **fixed seed** (`config.yaml: seed`), deterministic.
- No writer appears in two splits.
- **Writer eligibility:** at least `min_eligible_targets = 20` valid targets and at least 10 reference candidates. Others are excluded and logged.
- Save the three manifests plus a **hash**. Record and **lock the test manifest hash**; the test split is opened only once, at the very end (SRS 10.5).
- Fill `config.yaml: split_hash`.

**Test T01 (automated, `tests/test_data.py`):**
1. Train, val and test writer sets are disjoint.
2. Every sample's references come from the target's writer.
3. The target is not among its own references.

**Done when:** T01 passes; test manifest hash recorded and locked.
**Evidence:** manifests with hashes.

### 1.3 M1-T5: Dataset and loader (DATA-03) [LOCAL code + KAGGLE run]
**`dataset[i]` returns:** `refs [10,1,32,128]`, `target [1,32,128]`, `ids [10]`, `length`, `mask [10]`, `writer_idx`, `sample_ids`. Dtype float32, range [-1,1].

**Preprocessing (every image):**
1. Read as grayscale. Never modify the raw file.
2. Crop to the ink with a small margin.
3. Scale to height 32, keeping aspect ratio. If the width exceeds 128, scale down to fit 128.
4. Pad on the right with white. Range `[-1,1]`, **white = +1, ink = -1**.
5. **Record the original width** (the Page Builder trims padding later).
6. **Training-only augmentation:** rotation about +-3 degrees, small shear, horizontal stretch about +-10%, small brightness and contrast change. **No flips, no heavy blur.** **Never augment val or test.**

**Reference sampling (DATA-02):** for each target, take 10 **distinct** images from the same writer with **any label** (capitals, digits and punctuation are fine), never the target itself. Do not use only clean lowercase references: at use time the Word Cutter cuts mixed words from a real photo, so the model must see the same kind of input in training.

**Even sampling:** cap each writer per epoch so a few prolific writers do not dominate. Report letter and word-length frequencies.

**Text ids:** 0 = PAD, 1..26 = a..z; `length` (1..10); `mask` is True where there is a real letter.

**Performance:** the loader must not starve the GPU (`num_workers`, cache preprocessed tensors).

**Smoke test S1:** load 32 samples and save a preview grid; shapes and range match Section 6 and the images look like words.
**Phase 1 check (SRS 7.5):** at 32 x 128 a 10-letter word is scaled down a lot. **Look at 20 real 8 to 10 letter words after preprocessing.** If they are not legible, raise it **immediately** (options: fewer letters, for example 8, or a larger canvas, both through change control).

**Done when:** shape and range tests pass, preview grid saved, loader is not slow.
**Handoff:** once the loader is merged, tell the group (Zaid, Amaanullah and Jalal are waiting).

### Phase 1 exit checklist (your part)
- [ ] T01 passes, manifests and hashes saved
- [ ] Loader and S1 pass, shape/range tests pass
- [ ] Legibility of 20 real 8 to 10 letter words checked
- [ ] Effort log filled in; recalibration at the end of P1

---

## PHASE 2: Reader Check (M1-T6) and font baseline (M1-T7)

### 2.1 M1-T6: Reader Check [LOCAL code + KAGGLE GPU training]

**What it is:** a CNN with **CTC loss**. It reads a sequence of letters from an image without being told where each letter is.

**Design (SRS 4.5):**
- Input `[B,1,32,128]` -> CNN reduces the image to **32 time steps** -> `Conv1d` layers -> **27 classes** (0 = CTC blank, 1..26 = a..z) -> `log_softmax`.
- Loss: `CTCLoss(blank=0, zero_infinity=True)`.
- **Start with convolution only.** Add one small bidirectional recurrent layer only if real-image CER stays above target (a documented exception).

**Output format (contract):** log-probs `[32,B,27]` (**T,B,C order**), input lengths `[B]` (all 32).

**API (give to Zaid):**
- `Reader(image)` returns log-probs and lengths
- `reader_loss(images, ids, lengths)`

**Usual CTC pitfalls:**
```python
# 1) always log_softmax
logp = out.log_softmax(dim=-1)          # [B,T,C] or whatever your layout is
logp = logp.permute(1, 0, 2)            # CTC needs [T,B,C]
# 2) input_lengths = torch.full((B,), 32, dtype=torch.long)
# 3) never pass PAD (0) in targets; cut targets by length
loss = ctc(logp, targets, input_lengths, target_lengths)
```
`inf`/`NaN` loss usually means the label is longer than the input or the lengths are wrong. Use `zero_infinity=True` and check lengths.

**Training protocol:**
1. Train on **real train images only.** **Never use validation or test images.**
2. First the **S2 overfit test:** train on only 200 real words, CER should reach about 0. If it fails, check the model, loss and labels before anything else.
3. Then full training; monitor validation CER.
4. Save a checkpoint every epoch, keep the last 3 plus the best by validation. Copy to a Kaggle Dataset or Drive.
5. Fixed seed, save the config and run log.
6. Target: **real validation CER <= 20%** (provisional, EV-09). If you miss it, report it, do not hide it.

**After freezing (required):**
```python
reader.eval()
for p in reader.parameters(): p.requires_grad_(False)
# check: gradients still reach the input image
x = torch.randn(4,1,32,128, requires_grad=True)
reader_loss(x, ids, lengths).backward()
assert x.grad is not None and torch.isfinite(x.grad).all()
```

**Done when:** val CER <= 20%, S2 passes, gradient check passes, checkpoint saved.
**Test T03 (your part):** forward shapes match Section 6, loss is finite, gradients reach only the intended parameters.

### 2.2 M1-T7: Font baseline [LOCAL + KAGGLE]
**Goal:** a "computer-made" handwriting for comparison. The GAN should beat plain fonts (EV-06 and EV-02 report font results separately).
1. Choose **3 to 5 free handwriting fonts** and **check their licences**.
2. Render words and lines (Pillow/OpenCV) with **small random shifts and tilts (seeded)**.
3. Pass them through the same **32 x 128 pipeline**.
4. Deliver `baseline/render_font.py` and a sample sheet.

**Done when:** the script runs and the sample sheet exists.

### Phase 2 exit checklist
- [ ] Reader val CER <= 20% (EV-09), S2 passes, frozen checkpoint saved
- [ ] Font baseline script and sample sheet
- [ ] Your share of volunteer collection (each member collects 5 volunteers, SRS 7.6)

---

## PHASE 3 and PHASE 4: Support role

Your Reader is now used in Zaid's joint training. Your job:
- Give Zaid a stable `Reader`/`reader_loss` and a frozen checkpoint; no shape changes.
- **Gate G3 (end of P3)** on validation writers: your Reader measures the **CER on generated words (<= 50%)**. The other two criteria (variation score, style swap M3-T4) belong to other owners. If a criterion fails, follow SRS 8.7 troubleshooting, then fallback F2 (SRS Section 13), and record the decision with evidence.
- **P4:** once the best checkpoint is chosen, help **freeze the evaluation protocol**; tune on **validation only**.
- Troubleshooting that touches you: "CTC loss inf/NaN" -> `zero_infinity=True`, check lengths.

---

## PHASE 5: Evaluation (M1-T8) [LOCAL + KAGGLE + people]

### 5.1 M1-T8: Metrics and transcription tools
1. **Implement CER/WER yourself** (edit distance), then cross-check with a library (`jiwer`).
   - Example: ref `hello`, hyp `hallo` -> CER = 1/5 = 20%.
   - Tests on known strings (T08).
2. **Transcription sheet** (SRS 10.4) and a **scoring script**.
3. Report template ready.

### 5.2 EV-02 Readability by transcription
1. Pick **200 generated + 200 real + 200 font words** **by seed, not by looks**; generated words from held-out writers, valid vocabulary.
2. Show each image alone, in **random order**, without saying which type it is.
3. At least **2 different people** type what they read for each word.
4. Compute CER and WER: report **real, generated and font separately**.
5. Optional (S-10): an independent recognizer (note: some were trained on IAM and may have seen your test writers).
- **Target:** generated CER <= 30% (provisional).

### 5.3 EV-03 Seen vs unseen words
On held-out writers, report **exact match and CER separately** for words in the training vocabulary and new words. Report only, no target.

### 5.4 FR-09 Locked evaluation
Open the test split **only once**, after the protocol is frozen. Export metrics, configuration, seeds and sample outputs.

**Evidence (SRS 11.2):** transcription sheets and scores, metric files with configuration and seeds.

---

## 3. Your deliverables (SRS 7.7)

- [ ] Dataset audit report
- [ ] `writer_map.csv`
- [ ] Master and split manifests with hashes
- [ ] Preprocessing script
- [ ] Sample preview grid
- [ ] Data loader with tests
- [ ] Rejection report (excluded writers and labels)
- [ ] Licence note
- [ ] Automated leakage test (T01)
- [ ] Volunteer collection log (IDs only, no names)
- [ ] Reader Check checkpoint and `models/reader.py`
- [ ] `baseline/render_font.py` and sample sheet
- [ ] `evaluation/metrics.py`, transcription sheet and scoring script
- [ ] Module README explaining how to run everything

## 4. Definition of done (every task, SRS 12.3)

Tests pass -> the "done when" condition is met -> reviewer (Zaid) approves and it is merged -> module README written -> no hard-coded paths or settings -> evidence file saved.

## 5. Git and review routine

- One feature branch per task (for example `huzaifa/m1-t3-manifest`). Merge only after Zaid approves and the contract tests pass.
- **You review Jalal (Module 4):** his Inspector, Word Cutter and Page Builder. Check shape asserts, seeds, no hard-coded values, tests.
- Weekly integration meeting (30 to 45 minutes): demo, contract tests, issue log, effort log.
- If code and SRS disagree, fix one of them the same day.

## 6. Common mistakes to avoid

1. Treating a form ID as a writer ID.
2. Filtering reference crops to lowercase only.
3. Lowercasing capital-letter labels so they pass the filter.
4. Forgetting `log_softmax`, or giving CTC the wrong order instead of `[T,B,C]`.
5. Using validation or test images when training the Reader.
6. Augmenting validation or test data.
7. Committing raw data, checkpoints or volunteer photos to Git.
8. Quietly changing shapes or constants (needs change control).
9. Leaving the frozen Reader without `eval()` and `requires_grad=False`, or breaking gradient flow through it.
10. Opening the test manifest for tuning.

## 7. Next step

After the setup is finished, start **M1-T1 (audit)**. Share the cell outputs (PNG count, first lines of `words_new.txt`) and the writer mapping path becomes clear.
