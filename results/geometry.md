# Where CARVE loses Dice

**Geometry fine-tuning reached 85.71% mean Dice on 218 test participants.** The [native subpixel model](subpixel.md) scored 85.67%. The gain of 0.045 percentage points has a paired 95% bootstrap interval of −0.001 to +0.090 points. This small difference is inconclusive. We retain the original checkpoint as the default because it also gives lower mean absolute thickness error.

## What happened on the lowest-scoring scans?

We ranked each partition separately using the frozen subpixel model against A1. We examined validation errors to design the objective. Test ranks are descriptive only. The lowest decile rounds up to a whole scan. The ten lowest scans form a subset of that decile.

| Test group | Scans | Mean Dice | A1 thickness (px) | Absolute centre error (px) | Absolute thickness error (px) | Signed thickness bias (px) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lowest ten | 10 | 64.30% | 7.09 | 3.79 | 2.82 | +1.52 |
| Lowest decile | 44 | 73.23% | 7.76 | 2.07 | 2.83 | +0.99 |
| Remaining | 388 | 87.10% | 9.97 | 0.91 | 1.86 | +0.27 |

The lowest scans combine thinner walls with larger placement errors and excess predicted thickness. Moving an entire six-pixel strip by two rows leaves only four rows of overlap. Even perfect thickness in that example gives 66.7% Dice.

- **Localization failure.** The worst scan scored 43.83%. Its mean absolute centre error was 18.17 pixels. For 68 of 266 annotated columns, both A1 edges fell outside their respective 33-row input windows. The fine stage has limited evidence to recover from that initial displacement. On the same scan the new checkpoint scored 43.85%.
- **Reader variability.** On the second-lowest scan, CARVE scored 50.65%. A1's repeat tracing agreed with the first at 41.28%, and A2 agreed with A1 at 39.67%. A single reference gives only one view of this case.
- **Thickness failure.** The sixth-lowest scan had 1.56 pixels of mean absolute centre error, but the predicted strip was on average 5.01 pixels thicker than A1.

Using the same original ranking, the new model averaged 73.36% on the bottom 44 and 64.24% on the lowest ten. The extreme failures remain. Group means here weight scans equally. Selecting on the previous score can induce regression to the mean, so use the full participant comparison for model decisions.

[Validation groups](geometry/val_groups.csv) · [Test groups](geometry/test_groups.csv)

## How consistent are the readers?

We followed the [original CUBS study](https://doi.org/10.1016/j.ultrasmedbio.2021.03.022) in distinguishing repeat readings from agreement between different readers. We calculated the following Dice scores ourselves on [CUBS v1](https://data.mendeley.com/datasets/fpv535fss7/1). Each pair uses only the intersection of its valid traced columns. Missing or invalid traces and empty intersections are skipped. Thickness error is the mean absolute vertical separation difference at shared columns.

| Pair | Matched test scans | Participants | Mean Dice (95% interval) | Thickness error (mm) |
| --- | ---: | ---: | ---: | ---: |
| A1 and A1 repeat | 426 | 218 | 81.37% (80.60–82.11) | 0.194 |
| A1 and A2 | 429 | 218 | 76.47% (75.45–77.41) | 0.253 |
| A1 and A3 | 140 | 73 | 84.75% (83.65–85.82) | 0.178 |
| A2 and A3 | 130 | 72 | 79.37% (77.47–81.16) | 0.260 |

A1 and A2 averaged 68.18% across 43 matched scans in the lowest decile and 77.38% across 386 remaining scans. Lower agreement accompanies some model failures. This association cannot determine which tracing is correct. A3 covers fewer subjects. The pairs cover different spans, and CARVE explicitly learns A1's tracing style. These comparisons establish neither a Dice ceiling nor superiority over human readers.

[Validation agreement](geometry/val_agreement.csv) · [Test agreement](geometry/test_agreement.csv)

## What changed in training?

The poorest 33 validation scans showed mean absolute centre and thickness errors of 2.09 and 3.57 pixels, compared with 0.90 and 1.88 on the other 290. We tested separate penalties for centre displacement and relative thickness. [Kervadec et al.](https://proceedings.mlr.press/v102/kervadec19a.html) motivate combining boundary information with regional overlap. CARVE implements its own [coordinate loss](../src/subpixel.py) on paired traces.

Starting from the previous best weights, we fine-tuned both refinement stages on all 1,408 eligible training scans for 12 epochs. The locator and initial interface models remained fixed. The full 2,176-scan cohort retains the same 13 exclusions, 323 validation scans and 432 test scans. Both sides stay in the same partition.

The new loss smooths predicted offsets over 17 columns and computes continuous Dice from summed overlap and area within each scan. It adds smooth L1 penalties on centre error divided by reference thickness (floor 4 pixels) and half the log thickness ratio. The fine loss has unit weight and the coarse loss has weight 0.25. Training combines five times this objective with 0.10 times the previous loss. Unannotated columns do not contribute labels.

Validation selected epoch 8. We searched the original 96 configurations, then tested 48 additional combinations at the selected smoothing level. The decoder applies the full centre adjustment and 75% of the thickness adjustment, smooths with a Gaussian standard deviation of 12 columns and scales width by 1.02. Validation Dice reached 85.568% against 85.561% previously.

[Epochs](geometry/epochs.jsonl) · [Validation settings](geometry/selection.json) · [Checkpoint hashes](geometry/run.json)

## Paired test comparison

| Metric | Subpixel | Geometry |
| --- | ---: | ---: |
| Dice | 85.667% | 85.712% |
| IoU | 75.35% | 75.42% |
| Precision | 84.19% | 83.99% |
| Recall | 88.50% | 88.81% |
| Thickness MAE (mm) | 0.1484 | 0.1494 |
| Participants above 90% Dice | 34 | 33 |

Dice improved for 119 participants and fell for 99. We scored the native raster on all A1-annotated columns and averaged sides within participants before averaging participants. Intervals use 5,000 participant bootstrap draws with seed 42. The model comparison resamples paired differences. These intervals omit retraining variability. Earlier experiments used the same test cohort. Independent validation is still needed.

[Full metrics](geometry/summary.csv) · [Distribution](geometry/distribution.csv)

## Reproduce

Build the [upstream caches](subpixel.md#reproduce-the-experiment) once. Use fresh output folders. The audit writes local scan rankings containing identifiers. Only aggregate outputs belong in the repository.

```bash
python scripts/audit_boundaries.py CUBS.zip --cache runs/subpixel --split val --out runs/audit_val
python scripts/train_subpixel.py --cache runs/subpixel --geometry-from models/subpixel.pt --epochs 12 --out runs/geo_fit
python scripts/select_subpixel.py --model runs/geo_fit/best.pt --cache runs/subpixel --out runs/geo_select
python scripts/audit_boundaries.py CUBS.zip --cache runs/subpixel --split test --out runs/audit_test
python scripts/compare_subpixel.py CUBS.zip --cache runs/subpixel --observers runs/observers --native-control --control models/subpixel.pt --checkpoint models/geometry.pt --out runs/geo_eval
```

The last command evaluates the released checkpoint. Substitute `runs/geo_select/geometry.pt` to evaluate a fresh training run. To inspect the original ten lowest scans locally, join the first ten rows of `runs/audit_test/ranked_local.csv` with `runs/geo_eval/per_scan.csv` by case.
