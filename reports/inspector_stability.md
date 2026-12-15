# Inspector stability · M4-T2

In Zaid’s shared trainer, log these values from `inspector_metrics(real_scores, fake_scores)` at the trainer's normal TensorBoard cadence. Pair them with Inspector loss, Generator adversarial loss, variation and the generated sample grid from the same run.

| Scalar | Meaning |
| --- | --- |
| `accuracy` | Equal-weight mean of the real and fake classification rates. Zero logits count as real. |
| `mean_real_logit`, `mean_fake_logit` | Average raw scores for real and generated word images. |
| `real_to_fake_hinge_ratio` | Mean real hinge contribution divided by the mean fake contribution with a small denominator floor. |
| `real_hinge`, `fake_hinge` | Individual hinge terms. Read these alongside the ratio when a denominator approaches zero. |

- When the Inspector stays near perfect during joint training and the samples or variation stall, check input range and polarity, detach behavior and spectral normalization. Agree with Zaid on a smaller `lr_d` as a single validation experiment.
- When outputs are blurry and the scores barely separate, verify that Inspector updates and generator adversarial gradients are present. Review the adversarial loss weight with Zaid.
- When the same word looks identical across seeds, check the variation score and grids. Ask Zaid to verify fresh noise reaches the generator and review whether the Inspector is overpowering it.
- Near-perfect accuracy is expected for the S5 real-versus-random-noise sanity check. Use actual Generator outputs when diagnosing joint training.

Record the run seed, split hash, checkpoint ID, configuration, change and observed effect. Attach the approved private TensorBoard plots after joint training.
