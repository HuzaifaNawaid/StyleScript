# Reference-conditioned training

Use the numbered sections in [notebook 05](../notebooks/05_reference_training.ipynb). The restricted CPU demo and previous GAN and S3 experiments have separate paths. This program never reads those runs. Keep IAM, private review keys, generated evidence and trained states off Git.

## Stage 0

1. Use a fresh Colab runtime signed in as Auroveon. Pick a T4 or equivalent with full precision. In section 1 select `DEVICE = "cuda"`, `RUN_NAME = "seed51-reference-v1"` and `RESUME = False`. CPU is available for a separate run. Keep the same device type, software versions and published source for continuation.
2. Run sections 2–5 in order. Authorize Drive on Auroveon. Verify the printed commit. The default My Drive paths are `StyleScript` for IAM and Module 1 and `StyleScript_Module3/checkpoints/m3-t2-writer-check/full` for Writer Check. Shared folder shortcut names can differ. Point the variables at existing folders. No historical checkpoint or second IAM copy is needed. Extraction uses ephemeral Colab storage. No Kaggle credentials are required with the existing archive.
3. Run sections 6 and 7. The preflight verifies train/validation digests against split and lock metadata, writer indices, ink audit and validated judges, hashes the archive and checks the unlocked crop paths. It never reads the locked test manifest. The initial checkpoint and evaluation at zero updates are saved. Stop on any mismatch.
4. Results and checkpoints live under `MyDrive/StyleScript_Module2/{outputs,checkpoints}/m2-reference/seed51-reference-v1/`. Only one runtime may write a run. A new run refuses populated directories.

## Stage 1

In section 8 set `RUN_TRAINING = True`, `STAGE = "initial"`, `TARGET_UPDATES = 100`, `APPROVAL = None` and `WEIGHT = None`. Run once, review section 9 and verify recovery in a fresh runtime with `RESUME = True` in section 1 and sections 2–7 unchanged. Section 7 should display initial step 100. In section 8 set the absolute target to 4000 and run. Intermediate targets are also supported. If interrupted, rerun sections 1–7 with resume enabled, then section 8 with the saved stage and desired total. Never use a second process on the same run.

- Seed 51. Fresh global-residual Generator including its Text Encoder, 320,193 parameters. Fresh Style Encoder projection and an independent trainable copy of the frozen Writer Check body. Adam starts empty, with learning rates 0.0002 and 0.00005 for the copied body, betas 0.9 and 0.999.
- The initial vocabulary uses train labels of 2–6 letters occurring for at least 20 writers, plus `size` for z. The 524 writers contribute eight distinct labels each per sampler epoch. Two rounds of four give 131 updates. Each batch uses eight different writers, with a single style per four targets. Ten distinct reference crops per writer exclude all four target transcriptions case-insensitively. Different occurrences of a reference transcription are permitted. Reference choices rotate by step. Geometry is deterministic, with no augmentation or noise.
- The seeded schedule rotates labels and then individual crops. One of eight slots goes to a rotating j/q/x/z label when available with sufficient regular labels. This intentionally changes the frequency distribution. Inspect `sampler.json` for the planned 4,000 updates. Crop coverage is partial because common labels recur across many images. This is a writer-balanced curriculum, not an exhaustive pass through IAM.
- Ink is (1 − image) / 2. The objective combines 0.50 normalized absolute ink error with foreground weighted 3× from ink 0.25, 0.30 soft Dice loss using squared masses and 0.20 relative soft coverage gap averaged at 0.25, 0.5 and 0.75 ink with 0.15-wide ramps. All terms are per-image. The coverage term measures tone distribution. It cannot guarantee correct shapes. Reader is inference only. Writer Check supplies initialization only. Inspector is absent.
- Permanent panels at 0, 100, 250, 500, 1000, 2000, 4000 and subsequent thousand-update boundaries include grids, reconstruction, overlap, saturation, Reader metrics and last-update gradients. Every requested endpoint also gets evidence. Recovery states include model, optimizer, RNG, sampler epoch and offset, stage history and identity. Saves are atomic at each epoch, every 100 steps and at milestones. The latest three recovery and three epoch points are retained alongside milestones. Best pointers rank held-out in-curriculum reconstruction within stage. Use visual evidence for selection. A completed milestone's digest must match on reopen. For a damaged latest file preserve the original directory, recover into a separate copy of this run through the last verified step with its matching output records, and resume there.

## Evaluation and progression

Section 9 opens blind sheets first. Review multiple updates separately with the intended labels hidden. An AI reviewer may provide a JSON object mapping W001 through W164 to readings or ?. Section 10 scores this as preliminary with zero human reviewers. Keep `private-key.json` and all labeled sheets out of the blind review. Formal signed human evaluation remains separate. Set `BLIND_ONLY = False` for the grids and metrics after review.

The 32 training images use fixed evaluation references. The 100 in-curriculum, 32 outside-curriculum and 32 novel images use held-out writers. Outside labels occur in the wider eligible training set. Novel labels are absent even from case-folded available train references. These definitions remain tied to the original scope when vocabulary expands. Compare substitutions across columns of `swaps.png` against `references.png`. Changes in pixel distance alone cannot establish style transfer.

At 4000 review whether distinct letter forms, spacing and endings are emerging, dark ink is sustained and substitutions change the intended letters across writers. CER alone never stops the run. If improvement warrants continuation copy the actual SHA from section 7 or 9, then in section 8 use

```python
RUN_TRAINING = True
STAGE = "supervised"
TARGET_UPDATES = 12000
APPROVAL = {"approve": STAGE, "sha256": "<reviewed step-04000 digest>",
            "evidence": "<replace with observed evidence and approval>"}
WEIGHT = None
```

Run the edited cell including its execution block. Once the first new-stage checkpoint exists resume that stage with both approval and weight set to None. If interrupted before that checkpoint the parent still needs the same transition request. Never supply the placeholder text as approval.

| Stage | Absolute endpoint | Evidence needed before entering |
|---|---:|---|
| initial | 4000 | Verified Stage 0 |
| supervised | 12000 | Promising strokes and noncollapsed ink |
| content | 14000 | Recognizable held-out letters and successful controlled text changes |
| style | 16000 | Content survives review, plausible reference sensitivity |
| adversarial | 22000 | Stable words and style swaps without content drift |
| expanded | 32000 | Preserved readability and realistic variation under noise |
| full | 52000 | Wider vocabulary and unseen-writer results support expansion |

Later budgets are proposed limits. Each transition requires a reviewed endpoint, explicit next-stage name, digest and rationale. Content and style each require a separately calibrated positive weight up to 0.05, adversarial up to 0.10. Earlier losses persist. The trainer checks the authorization record. The reviewer judges visual quality. Halt progression for collapse or persistent gray bands. The adversarial phase halves generator-side learning rates, introduces a fresh hinge Inspector and ramps independent noise on the auxiliary branch. Reconstruction stays anchored at zero noise. Expanded vocabulary starts with train words of up to eight letters from at least five writers, then all eligible words. Test evaluation stays locked.

These stages refine SRS Sections 8.2–8.5. Grouped sampling, discriminative body initialization, deterministic inputs, the composite reconstruction objective, delayed judge losses, graduated noise, learning rates, stage budgets and fixed validation panels are experimental decisions. Preliminary reviews and panel metrics do not replace final evaluation. No S3 decoder transfer is enabled. Any future transfer needs a separately named, explicitly reviewed initialization and fresh optimizer. Full training states are internal recovery artifacts. A future inference export will use only the two agreed keys `style_encoder` and `generator`.

## Recovery details

The stage clock records cumulative training-loop wall time through the save, including intervening evaluations within a call. GPU hours exclude startup, disconnected intervals and evaluation after that save. Colab account billing can differ. CUDA kernels may produce small numerical differences across devices. Archive and source hashes, configuration, device type and PyTorch version are pinned. Preserve the printed checkout commit. To resume an older joint or corrective run use its original checkout and configuration because those trainers compare the entire configuration including added sections. No legacy weights have been converted.
