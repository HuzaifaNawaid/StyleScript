# Joint GAN training and inference handoff

Run [the joint-training Colab notebook](../notebooks/03_joint_gan_training.ipynb) after publishing the
source on `zaid/module2`. [train.py](../train.py) is also a shell entry point. Run `python train.py --help`
for path, device, absolute budget, and initialization options.

## Source and evidence

- Module 3 sources come from `origin/amaan/module3` at `81703fb`. The training writer index remains
  Huzaifa's sorted, contiguous T4 mapping. The Writer Check uses its internal training-writer holdout.
  The joint trainer verifies the Writer Check's local index against T4, its embedded mapping and
  the actual train loader before running any update.
- Module 4 sources come from Jalal's V9.1 source ZIP. The handed-off S5 replay reached sign
  accuracy 1.0 at step 30 against noise (validation hinge loss about 0.0080). That is a component
  smoke test. The Drive link for that optional checkpoint returned 404. Start the Inspector fresh.
- The 320,193-parameter global-residual Generator is the default for joint training. Its masked
  position-weighted residual gives all decoder columns a path to valid conditioning. Existing S3
  and baseline weights still use their original architectures. The formal S3 run used balanced
  L1 on CPU and substantially improved reconstructed strokes and word endings. At update 25,000
  the Reader measured 43.28% CER and 67/200 exact matches on the fitted crops. Right-region ink
  recall was 87.25%. Borderline and unreadable crops remained, and this fit does not establish held-out
  or reference-conditioned readability. The joint baseline follows SRS 8.2 with hinge, Writer
  Check cross-entropy and Reader CTC. It starts without a reconstruction objective.
- V9.1 uses Tesseract and RapidOCR to propose inference crop boundaries. This is a Module 4
  deviation from the SRS Section 3 restriction on off-the-shelf OCR. It needs to be recorded
  before claiming segmentation compliance. The joint GAN uses IAM crops and the project Reader.
  Local V9.1 photo segmentation and its tests require Tesseract 5 with English data
  (`sudo apt install tesseract-ocr tesseract-ocr-eng` on Mint) and the Python requirements.
  The GAN notebook does not need those OCR packages for IAM training or tensor export. The
  licensed Caveat font is included for Jalal's synthetic layout fixtures only.

## Run in Colab

1. **Sections 1–6**. Mount Drive with the account that can read the handoffs. Use
   `GAN_DEVICE = "cuda"` for substantial training or `"cpu"` for the bounded smoke checks.
   The default shared input root is `/content/drive/MyDrive/StyleScript`. The writable root
   is `/content/drive/MyDrive/StyleScript_Module2`. If needed, set `WRITER_DIR` to the mounted
   Amaan handoff folder containing `best.pt`, `training_writer_index.json` and
   `writer_check_report.json`. Keep the Reader's selected checkpoint and report together.
2. **Sections 7–10**. Run artifact verification. Expect PASS messages for the T4 manifests,
   writer index and locked-test metadata, T5 exclusions, Reader input gradients and Writer
   Check report. The locked test CSV is never opened. The small vocabulary uses the 12 most
   frequent eligible training words that have validation targets. Validation keeps its
   independent writer split. GPU defaults to batch 32, CPU to batch 4.
3. **Sections 11–12**. Run one real IAM S6 update in memory, then the S7 restart in a separate
   smoke run. Expect finite losses, four nonzero gradient norms, frozen judges and both Adam
   counters at 2 after resuming from update 1.
4. **Sections 13–14**. Use `P3_RUN = "seed50-p3-fresh"`, `P3_RESUME = False`,
   `P3_EPOCHS = 1`, `P3_MAX_UPDATES = min(100, p3_steps_per_epoch)`, and
   `P3_WARM_START = None`. The trainer uses full precision, both Adam learning rates
   0.0002, betas (0.5, 0.999), and three Generator loss weights of 1.0. Inspect the partial-run
   review or epoch validation before committing more compute. First check gradients,
   Inspector logits and sample grids against [Jalal's monitoring rules](Module4_Inspector_Stability.md).
   The first GPU-hour budget can be estimated using the measured first invocation.
5. **To continue**. After remounting and rerunning 1–10 as needed, rerun section 13 with the
   same run name, data, initialization, batch, device and config. Set `P3_RESUME = True`.
   Increase `P3_MAX_UPDATES` to a larger **absolute** total, or set it to `None` and increase
   `P3_EPOCHS`. For the first full epoch, use `P3_EPOCHS = 1` and
   `P3_MAX_UPDATES = None` if the previous stage stopped partway through it. Skip sections
   11–12 on routine resumes. Run only one Colab runtime for a particular run name. Keep the
   CPU thread count, PyTorch build and GPU model consistent with the saved run.
6. **Section 15**. After G3 review, choose a fresh expanded run name and set
   `RUN_EXPANDED = True`; size 0 enables all eligible training words. It can start from the
   P3 best-validation model weights for all three trainable networks. Its new dataset scope
   has separate optimizer, sampler and validation records. The expanded run subsequently
   resumes exactly within its own scope. Preserve the selected P3 checkpoint file.
7. **Section 16**. After choosing a validation checkpoint, set `EXPORT = True`, select its
   run, and use a new export name. The exact checkpoint keys are `style_encoder` and
   `generator`. Use the included YAML when loading the export. The generated tensor uses
   Jalal's exact lowercase example in order, 16 float32 word images of shape
   `[16,1,32,128]` and values in `[-1,1]`. The tensor and accompanying `tokens.json` can
   go to V9.1 Section 10 on restricted Drive. This checks the contract. The actual lettering
   must be inspected before evaluating a rendered page.

Use a separate P3 arm if comparing the optional S3 checkpoint. It initializes the Generator,
including the Text Encoder, while the Style Encoder, Inspector and both Adam optimizers start
fresh. Use the fresh joint baseline first because S3 learned under synthetic writer vectors,
fixed sample noise and direct supervision on a small crop set.

## Checkpoint and validation behavior

Run records go under `outputs/m2-t4-joint-gan/RUN`, with TensorBoard events, `identity.json`,
`training_report.json`, epoch history, and each epoch's fixed validation grids and JSON.
Checkpoints go under `checkpoints/m2-t4-joint-gan/RUN`. They include all three trainable network
states, both Adam states, absolute paired updates, completed epochs, within-epoch sampler offset,
RNG state, immutable configuration and split and frozen judge identities. The epoch order and
augmentation are derived from the recorded seed and epoch. Recovery is saved atomically after
the first update, at the configured interval (default 100), and at an intentional partial stop.
The runner keeps the last three completed epoch checkpoints plus the lowest-CER validation
checkpoint, and uses the most recent eligible recovery on resume. A sudden disconnection may
leave updates since the last durable checkpoint to be replayed. S7 tests exact model and Adam
state recovery on CPU. Colab GPU replay has not been verified by the local tests.

Use SRS Gate G3 on IAM validation. It requires Reader CER at most 50%, visible seed variation
with legibility, and visible response to a fixed-text, fixed-noise style swap. The numerical
variation evidence reports mean pairwise pixel difference, repeat-seed equality and Reader exact
matches per word. Review the images alongside those numbers. Compare the Reader's generated
scores with its scores on real IAM targets and inspect the worst edit-error examples. Writer
classification is defined only for the training writer classes.
