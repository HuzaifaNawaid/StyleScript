# StyleScript Module 1 Roadmap — Huzaifa Nawaid

**Module:** Data and Reader · **Owner:** Huzaifa Nawaid · **Reviewer:** Zaid Ali Khan · **Huzaifa reviews:** Jalal Gul (Module 4)  
**Course:** AI Lab CSL 411, Bahria University Karachi · **Planned effort:** 10.5 points  
**Baseline:** [StyleScript SRS v2.1 review draft](StyleScript_SRS_v2_0.md). The SRS defines shared interfaces, gates and change control.

## Agent execution guide

### Starting point

- The local setup is complete. The folders, `.gitignore`, shared `config.yaml`, Module 1 stubs and `.venv` exist. Baseline pytest result: **3 skipped**.
- Local tools are Windows PowerShell in `D:\GITHUB\StyleScript` and `.\.venv\Scripts\python.exe`, with CPU-only PyTorch. Local tests use synthetic fixtures. IAM is absent locally.
- Run IAM work and all model training on **Google Colab GPU**. Use the [Kaggle IAM mirror](https://www.kaggle.com/datasets/nibinv23/iam-handwriting-word-database), ID `nibinv23/iam-handwriting-word-database`. The recorded listing is about 1.16 GB and displays an **Unknown** licence. Original IAM is for non-commercial research (SRS 5.3, 7.1 and Appendix D).
- The source repository is [public](https://github.com/HuzaifaNawaid/StyleScript). Apply SRS RU-03 to real manifests, audit previews, IAM images, credentials, checkpoints and participant material. Keep these artifacts in restricted storage. Keep raw personal photos local for consented volunteer testing.
- **Execution status:** K0 through M1-T5 have run and been verified on Colab. M1-T4 assigned 115,004 rows to 524 train, 66 validation and 65 test writers. Reader S2 passed with 1.44% fit CER. Through 60 full Reader epochs, resume and the frozen gradient check passed, and best validation CER reached 20.29%. T6 requires at most 20% before T7. See [execution progress](PROGRESS.md).

### Working agreement

1. Work in card order and finish one small step at a time. Give Huzaifa a five-line plan before coding. M1-T6 has separate P1 smoke and P2 validation steps.
2. Write ordinary Python modules with CLI entry points for scripts. Use `pathlib`, the one shared config, explicit seeds or generators and boundary shape checks. Edit Module 1 files and append only Module 1 config keys. Coordinate shared config values with their owners.
3. Every IAM script accepts `--root` and falls back to `IAM_ROOT`. Print the archive tree before choosing any paths. Supply the exact Colab command for each real-data step. Huzaifa runs it and returns the evidence. Huzaifa obtains credentials, mapping files and licensed fonts. The agent works from supplied files and outputs.
4. Keep secrets in Colab Secrets and out of code, config, notebook outputs and the repo. Huzaifa handles repository operations. Discuss Git workflow separately when requested.
5. Run `.\.venv\Scripts\pytest.exe -q` after each implementation step. Report the files, tests and results, Huzaifa’s next action, open questions and proposed next step. Update `docs/PROGRESS.md`, then wait for Huzaifa’s approval.
6. Preserve SRS §6 shapes, ranges, IDs and manifest columns. Proposed changes to model family, character set, word length, canvas, contracts, dataset, priorities, evaluation methods or targets go through SRS §12.4. F1 requires all four members’ approval. Huzaifa controls the single authorized test evaluation window in P5.
7. For completion, meet the card’s checks, save its evidence, document how to run it and get Zaid’s review for integration (SRS §§9.0, 11.2, 12.3). Report failed gates and unresolved decisions openly.

### Phases and handoffs

| Phase | Module 1 work | Dependency or gate |
|---|---|---|
| **P0** | K0, T1 audit, T2 writer mapping. Start volunteer recruitment. | DATA-01 evidence. Verified writer IDs or team-approved F1. |
| **P1** | T3 manifest, T4 splits/T01, T5 loader/S1, T6 Reader smoke/S2. | Zaid, Amaanullah and Jalal receive stable data interfaces. Review 20 long words and recalibrate effort. The team gate includes S1–S7. |
| **P2** | T6 full Reader validation and resume, T7 font baseline. Finish the five-volunteer contribution. | Give Zaid the frozen Reader and loss. Give study owners the font baseline. Team component gates follow SRS §12.1. |
| **P3** | Support small-vocabulary joint training and G3 reporting. | Use validation data to measure generated CER and report exact match. Zaid and other owners cover diversity, Inspector health and style swaps. |
| **P4** | Support checkpoint selection, end-to-end integration and protocol freeze. | Confirm reproducible validation evidence and sign the final protocol before test access. |
| **P5** | T8 metrics, transcription and locked evaluation. | Save T08 evidence, report study results, contribute report and demo. |

## Task sequence and acceptance

The commands below specify the planned CLI interfaces. When a card is implemented, the agent provides the exact runnable command with the paths Huzaifa has supplied.

### K0 · Colab bootstrap

- **File:** [`notebooks/01_module1.ipynb`](../notebooks/01_module1.ipynb). The first section is K0. The following sections restore the runtime, reproduce completed checks or reuse their Drive outputs, and run the pending Module 1 task. Save the repository copy with empty outputs and null execution counts.
- **Agent:** add cells for GPU verification and Drive mount. Use the public StyleScript checkout supplied by Huzaifa, with the clone/pull workflow to be confirmed when Git is discussed. Read the Kaggle API credential at runtime from Colab Secrets. Reuse the Drive ZIP if present. On Huzaifa’s run, download it when absent and extract to the VM at `/content/iam`. Export `IAM_ROOT` and print the relative tree by directory depth. Keep the large collection of extracted files on the VM and the ZIP, checkpoints and outputs on restricted Drive.
- **Huzaifa:** select the GPU runtime, provide the checkout and Drive directory, add the credential in Colab Secrets, and run the notebook. Share the GPU, extraction and tree output without credentials. Clear notebook outputs before saving a shareable copy.
- **Checks and exit:** inspect notebook metadata locally. Verify in Colab that the checkout, GPU, archive and `IAM_ROOT` are usable, and demonstrate that a fresh runtime can reuse the archive.

### M1-T1 · Dataset audit (DATA-01)

- **Files and API:** `data/audit_iam.py`, `tests/test_audit_iam.py`, restricted one-page audit and spot-check grid. Use `audit_dataset(root, cfg)` for the inventory. First run `python -m data.audit_iam --root ROOT --config CONFIG --out-dir OUT --inventory-only`. For the full audit, use `--labels iam_words/words.txt --compare-labels words_new.txt` in place of `--inventory-only`. The full run saves `dataset_label_audit.json` and `spot_check.png`.
- **Agent:** list the extracted structure, count PNGs, identify both TXT files and print their first lines. Check the IAM ID pattern such as `a01-000u-00-00` and match image IDs to label rows. Test inventory and sampling on synthetic directories. Implement the label parser after reading the actual file evidence.
- **Huzaifa:** run the inventory in Colab, share the two TXT previews and image count, and visually verify 20 seeded image/label pairs. Compare the observed count with 115,320 original IAM words. Compare writers to the original figure of 657 only when verified mapping makes that count possible.
- **Checks and exit:** every SRS §7.2 row has evidence or a stated pending status. Include the licence field and original IAM terms. Zaid reviews the report. A pending writer-mapping row flows to T2.

### M1-T2 · Writer mapping

- **Files and API:** `data/build_writer_map.py`, `tests/test_build_writer_map.py`, `writer_map.csv` with `word,form,writer`, and a restricted `writer_mapping_report.json`. Use `build_writer_map(...)` and `python -m data.build_writer_map --root ROOT --config CONFIG --mapping FILE --source A --out-dir OUT`. This CLI implements source A. A fallback source would require its own verified input and parser.
- **Agent:** try the sources in order: A (official IAM `ascii/forms.txt`), B (published writer-labelled lists such as FragNet), then C (trusted metadata from another IAM copy after verifying the match). Use any third-party lists as mapping evidence only and keep one image corpus. Report duplicate, missing and conflicting mappings, exclusions, coverage and source.
- **Huzaifa and team:** supply the mapping file and run the join in Colab. If A–C fail, the team can approve F1. F1 uses form grouping for references, splits and pseudo-writer classifier labels. T01 establishes form disjointness in that mode. IAM writer disjointness remains unverified. Make unseen-writer claims only from the approved volunteer protocol.
- **Checks and exit:** synthetic join, duplicate, conflict and missing-record tests pass. Every retained record has a verified writer or the approved F1 interpretation is recorded before use.

### M1-T3 · Master manifest

- **Files and API:** `data/build_manifest.py`, `tests/test_build_manifest.py`, pre-split `master_manifest.csv`, `manifest_rejections.csv` and `manifest_counts.json`. Use `build_master_manifest(...)` and `python -m data.build_manifest --root ROOT --config CONFIG --labels FILE --writer-map FILE --out-dir OUT`.
- **Agent:** follow the eight-column SRS §6.4 CSV contract, including portable root-relative paths and blank pre-split values. Use an exact full match of 1–10 lowercase ASCII letters. Keep original labels such as `Hello` and `don't` as reference-only rows when otherwise usable. Record missing, unreadable or unmapped items separately. Count target characters and target word lengths.
- **Huzaifa:** run against the audited inputs in Colab and return file, eligibility and rejection counts.
- **Checks and exit:** synthetic label, CSV and missing-file cases pass. All retained paths resolve. The original transcription, schema and counts are verified.

### M1-T4 · Writer splits, T01 and lock

- **Files and API:** `data/split_manifest.py`, `tests/test_split_manifest.py`, final master and three split CSVs, digest record and training-writer index. Use `split_by_writer(...)` and `python -m data.split_manifest --root ROOT --config CONFIG --manifest FILE --out-dir OUT`.
- **Agent:** apply SRS §7.4 eligibility, seeded ordering and 80/10/10 writer allocation. Include mixed-label reference-only rows. Use the stable serialization and SHA-256 procedure in §6.4. Set the shared `split_hash` to the derived split digest. Save the sorted training-writer index and the test manifest’s individual digest. Keep real manifests and lock records in restricted storage.
- **Huzaifa:** run the M1-T4 notebook cell and return `split_report.json` or save its notebook output. Record the actual `split_hash` in the shared config after verifying the report. Hand Amaanullah the training index for the Writer Check holdout. Keep the test CSV and split-assigned master in restricted `locked_test/` storage until P5.
- **Checks and exit:** deterministic and disjoint synthetic splits pass T01. Verify split membership, writer groups and that ten distinct same-writer references can exclude the target. T5 adds item-level T01 tests. Creation-time checks establish the lock. After creation, verify test content only during the authorized P5 window.

### M1-T5 · Preprocessing, dataset and loader (DATA-03)

- **Files and API:** `data/preprocess.py`, `data/loader.py`, `data/smoke_loader.py` and `tests/test_data.py`. Preserve `load_config` and `IAMWordDataset`. Use `preprocess_word(...)` and `python -m data.smoke_loader --root ROOT --config CONFIG --manifest FILE --out-dir OUT`.
- **Agent:** implement the Section 6 tuple in order: refs `[10,1,32,128]`, target `[1,32,128]`, ids `[10]`, length, mask `[10]`, writer index, and sample IDs. Images are float32 in `[-1,1]` with white at +1. IDs and batched lengths and training indices are int64. Mask is boolean. At validation and test, carry absent `writer_idx` through the evaluation collator and use the IDs for tracing.
- **Geometry and sampling:** crop grayscale to ink with a small margin, fit proportionally to the 32×128 canvas, center vertically and pad the empty area white. Record source and fitted widths as preprocessing metadata. Sample ten distinct mixed-label references from the same writer and split, excluding the target. Use seeded, capped sampling across writers. Starting cap: 20 targets per writer per epoch, adjustable through its Module 1 config key. Apply mild rotation, shear, stretch and brightness/contrast only during training. Keep evaluation deterministic.
- **Huzaifa:** run S1 on train or validation, share the 32-sample preview and loader throughput, and assess 20 real 8–10-letter words after preprocessing. If legibility fails, raise the issue with the team before changing word length or canvas.
- **Checks and exit:** shape, dtype, range, padding, seeds, augmentation and reference tests pass. Save the preview and legibility findings. Verify the data path supplies batches fast enough for Colab GPU training. Hand the contract and run instructions to all three teammates.

### M1-T6 · Reader Check

- **Files and API:** `models/reader.py`, `evaluation/metrics.py` for shared CER, and Module 1 tests. Preserve `Reader(image)` and `reader_loss(images, ids, lengths)`. Put `train_reader(...)` and resume in `models/reader.py`. Zaid owns the single shared `train.py`. Ask Huzaifa and Zaid before adding any Reader entry point to it.
- **Agent:** implement the CNN+CTC design. Inputs are `[B,1,32,128]`, and outputs are log-probabilities `[32,B,27]` plus int64 input lengths `[B]` of 32. Use log-softmax over classes and CTC with blank 0 and `zero_infinity=True`. Trim PAD from targets. Test finite loss and nonzero finite gradients to the input image through a frozen Reader, with parameters in evaluation mode and their gradients absent.
- **P1 step:** implement and run S2 on 200 eligible real training words. Decode CTC by collapsing consecutive repeats and then removing blanks. Use shared corpus CER from SRS §10.4. S2 passes when CER on that fit subset is near zero.
- **P2 step:** Huzaifa runs full training in Colab through the exact provided `train_reader` call with resolved root, train/val manifests, config, output path, seed and optional resume checkpoint. Use real train images for fitting and real validation CER for selection. Save to Drive every epoch. Keep three latest and the best. Restore model, optimizer, epoch/step, RNG, config and split version and verify an intentional restart. Log hours, failed runs and samples.
- **Checks and exit:** S2 and T03 pass, validation CER reaches provisional **≤20%**, and a frozen checkpoint with resume evidence is shared with Zaid. A miss is reported. Follow the documented small recurrent-layer exception only as allowed by SRS §4.5, and use formal change control for F3 changes.

### M1-T7 · Handwriting font baseline

- **Files and API:** `baseline/render_font.py` and sample sheet. Preserve `render_word(text, font_path, seed)`, and add line rendering through the word pipeline. Use `python -m baseline.render_font --config CONFIG --fonts-dir DIR --text-file FILE --seed N --out-dir OUT`.
- **Agent:** add small seeded shifts and tilts, use the same word preprocessing, and supply word images ready for Jalal’s Page Builder. Test reproducibility and the image contract on local fixtures.
- **Huzaifa:** obtain 3–5 handwriting fonts with suitable licences, record sources and restrictions, and generate the sample sheet. Coordinate with Amaanullah and Jalal for EV-06. The real, generated and font versions use the same intended text, resolution, background, margins and page settings. The reference crops come from a different part of the volunteer page.
- **Checks and exit:** script and seeded sample sheet run with the verified fonts, and the study owners have the word and line inputs.

### M1-T8 · Metrics, transcription and locked evaluation

- **Files and API:** `evaluation/metrics.py`, `evaluation/prepare_transcriptions.py`, `evaluation/score_transcriptions.py`, Module 1 tests, report template and a private answer key. T6 introduces shared `cer(ref, hyp)`. T8 adds `wer(ref, hyp)` and completes cross-checks with `jiwer`. Plan the scoring CLI as `python -m evaluation.score_transcriptions --responses FILE --key FILE --config CONFIG --seed N --out-dir OUT`. The IAM stimulus script also accepts `--root`.
- **Agent:** implement the SRS §10.4 scoring rules, seeded source-blind presentation, response coverage, counts and interval export. Include checks for empty submissions, whitespace and corpus weighting. Pair the answer key with the stimulus IDs. Keep the key and real responses in restricted storage.
- **Huzaifa and team:** sign the protocol with the frozen checkpoint, target values, seeds, planned item lists and deterministic rules for locked-test items. Huzaifa opens the IAM test split once in P5 after verifying the digest. Run the declared stages within that window. Record any bug rerun with the reason and version.
- **Checks and exit:** EV-02 uses 200 generated, 200 real and 200 font words and at least two different readers per item. Report CER/WER, counts and 95% intervals by source against the provisional generated CER **≤30%**. EV-03 reports exact match and CER for words present/absent in the training vocabulary and applies F1 claim limits if needed. Save T08 export metadata, seeded samples, failure examples and the report template. An independent recognizer is optional after the core gate under S-10.

## Team support and approval boundaries

- **P0–P2 volunteer work:** collect five of the team’s twenty participants with SRS §7.6 and Appendix B instructions, IDs V01–V20 and recorded consent. Keep raw photos local, share coded stimuli only under the recorded consent, and support deletion requests. The collected assessment set is reserved for testing and studies. Recruit at least six realism-test raters as your share.
- **P3 G3:** use the frozen Reader to measure validation generated-word **CER ≤50%**. Report exact match alongside it. Zaid, Amaanullah and Jalal cover seeded variation, Inspector saturation and visible style swap as assigned. If a criterion fails, record troubleshooting and bring F2 or F3 to the team before changing the model plan or protocol.
- **P4–P5:** contribute to the signed evaluation protocol and preserve the lock. Keep seeded figures, counts, failed outputs and run metadata alongside results. Write your report sections and take part in demo and viva preparation.
- **Approval and handoff:** Zaid checks manifests, leakage, loader shapes/range and the Reader interface. Huzaifa reviews Jalal’s Inspector, Word Cutter and Page Builder. Record weekly effort and issues. The team resolves contract or evaluation changes via SRS §12.4. A scientific result and a software implementation each need their own evidence.
- **External inputs still needed:** Huzaifa’s Colab checkout and Drive location, the Kaggle credential in Secrets, audited archive and mapping outputs, and licensed font files. These inputs belong to the relevant card. The docs record no verified dataset results or final team signatures.

## Roadmap change log

| Date | Area | Change |
|---|---|---|
| 2026-12-10 | Phase A and first Phase B review | Audited v2.0, recorded the completed local setup, switched IAM runtime to Colab, added K0 and explicit task cards, and documented approval gates. |
| 2026-12-10 | Final consistency pass | Consolidated duplicated tasks, aligned writer-label handling, deterministic manifests and locking with the SRS v2.1 review draft, and carried the public-source policy across both files. |
| 2026-12-10 | Reader and evaluation | Made the P1/P2 split and early shared CER dependency explicit. Aligned G3, participant handling, font study handoff and the P5 protocol. |
| 2026-12-10 | Setup reference | Retired the one-time setup instructions. Kept the verified local baseline and workflow in this guide. |
| 2026-12-10 | K0 | Added the no-output Colab bootstrap and synthetic tests. The first Colab run and Drive reuse evidence are pending. |
| 2026-12-10 | K0 evidence and M1-T1 | Recorded the first Colab run and observed TXT paths. Added the tested M1-T1 inventory stage. |
| 2026-12-10 | M1-T1 label audit | Recorded the successful Colab inventory and added full TXT comparison, image-label coverage and the seeded spot-check grid. |
| 2026-12-10 | DATA-01 evidence and M1-T2 prep | Recorded the 38.64% mirror label coverage and selected the authorized original IAM metadata as the next input to verify. |
| 2026-12-10 | Official metadata and writer join | Recorded the Colab extraction. Added source A writer coverage and the label-audit check for both documented word layouts. |
| 2026-12-10 | Official join evidence and M1-T3 handoff | Verified full official label coverage and the 657-writer source A join. Recorded the remaining DATA-01 visual review and reviewer sign-off. |
| 2026-12-10 | M1-T3 and visual review | Recorded Huzaifa’s 20/20 caption check and implemented the pre-split manifest, exclusion and count outputs. |
| 2026-12-12 | Single notebook and VS Code setup | Consolidated the tested K0 helpers and working Colab cells. Added the Drive input checks and the pending M1-T3 cell. |
| 2026-12-12 | Colab verification | Verified Drive archive reuse in VS Code and the M1-T3 manifest counts. Recorded the two unreadable PNG exclusions. |
| 2026-12-12 | M1-T4 implementation | Added writer eligibility, deterministic allocation, T01 creation checks, split digests and the P5 lock. Added the Colab cell. |
