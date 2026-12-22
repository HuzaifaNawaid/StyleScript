# StyleScript • Module 4 verification

Module Four · · SRS v2.0 §9.4 · V9.1

| Task | Evidence | Boundary |
|---|---|---|
| M4-T1 Inspector | models/discriminator.py, tests/test_discriminator.py, historical S5 curves and CSV | Step 30 accuracy 1.0 against noise, validation loss 0.008025. Joint GAN performance remains unknown. |
| M4-T2 Stability | workflow.log_inspector, stability_rules.md, tests/test_v91.py, Outputs/Inspector/TensorBoard | Nine historical tags read back across 11 logged steps, excluding undefined ratios. Live scalar writer tested separately. Zaid must agree the intervention policy and run joint training. |
| M4-T3 Cleaning | vision/hybrid.py, quality.py, 13 processed pages and masks | Development images only. Capture devices and writer independence are unverified. |
| M4-T4 Cutting | workflow.cutter, vision/boundary.py, segmentation.md | 13/13 development sets. T05 local retry checks passed. Full CLI consent flow and EV-08 remain open. |
| M4-T5 Layout | vision/page_builder.py, assignment.py, test_vision.py | Core newline, wrap, order, padding, seeded output and margins tested. 26 reference layouts saved. |
| M4-T6 Realism | Outputs/Development/P008/auto/layouts and Outputs/Assignment | Compare fixed and varied pages. Seeded spacing, scale, baseline and rotation. No human realism score claimed. |
| M4-T7 Optional styling | vision/finish.py, Outputs/Assignment/photo_tilt | DEV08 paper tone and illumination, −0.6° tilt. Metadata retains upright boxes and rotated polygons. |
| M4-T8 Evaluation | reports/segmentation.md, stress.csv, segmentation.csv and evaluation.html | Failure counts documented. Official 20-person report awaits collection. |

## Integration and review

Huzaifa reviews Module 4. Jalal reviews Amaanullah's Module 3 when the integrated code is available. Check consent before file processing, word order, safe rejection, deterministic outputs and deletion. Run T05 and T09 with Amaanullah. Zaid supplies ordered generated tensors and joint training evidence. Check for finite gradients, no training on volunteer inputs and matching model configurations. No sign-off is assumed.

The assignment uses licensed Caveat test words. Some accounting tokens include numbers, punctuation and capitals outside the lowercase Generator baseline. Use the lowercase integration example in the notebook until the team supports those tokens. Do not silently drop or change unsupported input.
