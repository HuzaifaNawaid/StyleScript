# Inspector stability | Review with Zaid
Record balanced sign accuracy, mean real and fake logits and both hinge terms against training step. The ratio is real hinge divided by fake hinge. Skip it below 1e-6 fake hinge. Inspect fixed-seed grids at the same steps.
- Near-perfect S5 accuracy against noise is expected. For sustained near-perfect joint accuracy with worsening generated samples, verify spectral normalization, compatible ranges, and gradient flow. Try a smaller Inspector learning rate.
- For blur, verify D updates and G adversarial gradients before increasing the adversarial weight.
- For identical outputs across seeds, inspect variation, check noise wiring and consider weakening D.
- For nonfinite losses stop, preserve logs, check tensors and restore the last finite joint checkpoint. Change one parameter at a time and record the outcome.
Joint runs and team agreement are pending. Do not substitute the S5 scores for GAN evidence.

## Joint training checklist
Use workflow.log_inspector on real and detached fake logits after each logged discriminator step. Record generator adversarial and total losses separately in the trainer. Save seed, configuration, checkpoint and fixed samples. The S5 replay excludes ratios when fake hinge is below 1e-6. Check the individual terms instead of treating the historical 8024.9 ratio as actionable. On a suspected collapse, alert Zaid, record both losses and compare one controlled change to the last stable run. Record decision, owner and recovery step. Agreement is pending.
