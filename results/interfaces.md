# Calibrated far-wall refinement

Can a model use the original ultrasound detail to position the two interfaces more accurately than a resized probability mask? We kept the dataset, reference observer, zero-based coordinate assumption and subject split from the [previous study](full.md).

## Results on the same 432 scans

**Mean Dice rose from 83.90% to 85.46%**, a gain of 1.56 percentage points (paired 95% bootstrap interval 1.24 to 1.88). Dice improved for 162 participants and fell for 56. The mean remains below the 90% target.

| Metric | Previous | Refined |
| --- | ---: | ---: |
| Dice | 0.8390 | 0.8546 |
| IoU | 0.7279 | 0.7502 |
| Precision | 0.7854 | 0.8352 |
| Recall | 0.9166 | 0.8884 |
| Predicted area / expert area | 1.196 | 1.084 |

The refinement reduced excess predicted area, but missed more of the expert wall. Keep the previous model available when comparing sensitivity to missed pixels.

Each subject contributes equally after averaging their eligible sides. The interval resamples 218 paired subjects 5,000 times with seed 42. The [aggregate CSV](interfaces.csv) includes the number of subjects whose score rose or fell. The same test cohort was used in earlier CARVE work, so this comparison still needs independent external validation.

## What changed

The [previous checkpoint](../models/farwall.pt) now locates the far wall. We average logits across horizontal flips, find the likely depth along the image and sample the original grayscale scan at 49 positions spaced 0.075 mm apart around that depth. This provides the second stage with local detail that was lost on the original 256 × 320 grid.

Two networks regress a center shift and a positive thickness, which keeps the lumen–intima interface above the media–adventitia interface. One reads ultrasound intensity and the first model’s probabilities. The other reads intensity and vertical gradients with random depth offsets during training. Both use the same calibrated sampling grid. The loss combines a robust boundary error and a continuous interval Dice term. Unknown columns carry no supervision.

The [CUBS v1 release](https://doi.org/10.17632/fpv535fss7.1) from [Meiburger et al.](https://doi.org/10.1016/j.ultrasmedbio.2021.03.022) contains 2,176 scans. The 13 scans excluded in the original study failed contour geometry checks. Both refiners trained on all 1,408 eligible training scans from 707 participants. Model and decoder selection used 323 validation scans from 163 other participants. Both sides stayed together. Only the scan and its calibration are required at inference. We used the same Manual-A1 annotated columns for native-resolution scoring.

We selected [profile epoch 26](profile_epochs.jsonl) and [edge epoch 24](edge_epochs.jsonl) by mean native-grid validation Dice. The [validation search](interface_selection.json) compared 36 combinations of model weights, sampling shifts and thickness scales. Equal weighting, no extra sampling shifts and a 1.04 thickness multiplier gave the highest validation Dice of 0.8546. We froze this choice before the test comparison. The released refinement checkpoint has SHA-256 `969b621ad355442fec8279b8d0c82fe52ab11337c5b9dbc90725558553d1a81c`.

## Why the target is difficult

On the validation subjects, Manual-A1 versus the repeat Manual-A1′ trace yielded 0.8151 Dice on 323 scans. Manual-A1 versus Manual-A2 yielded 0.7659 on 321 eligible scans. Each comparison uses only the shared traced span. These figures illustrate reference variability. They do not define an upper bound for a model trained to match one observer, and the scoring spans differ from the model evaluation.

The second stage needs a reliable first estimate, a longitudinal CUBS-style image and accurate isotropic mm-per-pixel calibration. A wrong initial location or scale can put both predicted interfaces on the wrong structure. The network returns a strip across the image width. Only expert-traced columns were evaluated. No clinical or 3D accuracy follows from these 2D results.

## Reproduce

Follow the [installation instructions](../README.md#run-the-project). Keep the public v1 ZIP unchanged. Use fresh output folders. The original trained locator stays fixed.

```bash
python scripts/prepare_full.py CUBS.zip --origin 0 --out runs/cohort
python scripts/score_full.py CUBS.zip --cache runs/cohort --checkpoint models/farwall.pt --out runs/full_eval
python scripts/cache_profiles.py CUBS.zip --cache runs/cohort --out runs/strips
python scripts/check_readers.py CUBS.zip --cache runs/strips
python scripts/train_interfaces.py --cache runs/strips --out runs/edges --epochs 30
python scripts/train_interfaces.py --reader edge --cache runs/strips --out runs/reader --epochs 24
python scripts/select_interfaces.py --cache runs/strips --profile runs/edges/best.pt --edge runs/reader/best.pt --out runs/selection
python scripts/compare_interfaces.py CUBS.zip --cache runs/strips --checkpoint runs/selection/interfaces.pt --baseline runs/full_eval --out runs/paired
```

To score the [released refinement weights](../models/interfaces.pt) directly, run the first three commands and the last command with `--checkpoint models/interfaces.pt`. Keep subject files, cache arrays and individual predictions local.
