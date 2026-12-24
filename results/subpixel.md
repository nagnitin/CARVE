# Native-resolution coarse-to-fine boundary refinement

The new model reached **85.67% mean Dice** on 218 test participants. The previous best A1 control scored **85.56%**. The paired gain was **0.102 percentage points** (95% bootstrap interval +0.038 to +0.168). Dice increased for 134 participants and decreased for 84.

| Test metric | A1 control | Subpixel |
| --- | ---: | ---: |
| Dice | 85.565% | 85.667% |
| IoU | 75.19% | 75.35% |
| Precision | 83.84% | 84.19% |
| Recall | 88.70% | 88.50% |
| Predicted area / reference area | 1.077 | 1.070 |
| Mean absolute LI error (pixels) | 1.551 | 1.535 |
| Mean absolute MA error (pixels) | 1.293 | 1.277 |
| Mean absolute vertical thickness error (mm) | 0.1505 | 0.1484 |

The model predicted slightly less excess area and gained precision while giving up some recall. Both boundaries moved closer to A1 by about 0.016 pixels on average. Errors still exceed one pixel per boundary. The [participant distribution](subpixel/distribution.csv) shows that 34 participants exceeded 90% Dice, up from 28. The lower tenth percentile barely moved, from 79.90% to 79.93%. The cohort mean remains 4.33 percentage points short of 90%.

## What the network sees

A resized ultrasound image helps locate the artery. The final decision about a boundary can depend on intensity changes within one original pixel. This experiment keeps the [locator](../models/farwall.pt) and [initial interface model](../models/interfaces.pt) frozen and trains a new [68,676-parameter network](../src/subpixel.py) to adjust their curves.

At each original column we copy 33 consecutive rows around each predicted interface. We store the distance between the continuous prediction and its nearest integer row. For example, if the initial LI prediction is 200.25, the centre sample is row 200 and the fractional offset is +0.25. A sample at the initial prediction combines 75% of row 200 with 25% of row 201. This interpolation provides a continuous coordinate and cannot recover missing image detail.

| Stage | Input per interface | Lateral context | Prediction |
| --- | --- | --- | --- |
| Coarse | 25 samples from −12 to +12 pixels at unit spacing | Four residual blocks with dilations 1, 4, 16, 8 | Centre shift and log thickness change |
| Fine | 17 samples from −4 to +4 pixels at half-pixel spacing around the updated position, plus 16 differences | Four residual blocks with dilations 1, 2, 4, 1 | Additional shift and log thickness change |

Both stages retain every lateral column. Differentiable interpolation lets the fine loss update the coarse network through the sampling positions. Multiplying the previous thickness by an exponential keeps LI above MA. Offsets are continuous and can be smaller than the sampling interval. The model can still miss a wall when the initial localization falls outside the narrow sampled region.

## Training and model selection

We processed the 2,176 scans in [CUBS v1](https://data.mendeley.com/datasets/fpv535fss7/1) from [Meiburger et al.](https://doi.org/10.1016/j.ultrasmedbio.2021.03.022). The existing eligibility checks excluded 13 scans. We retained the seed-42 participant split, keeping both sides together.

| Split | Participants | Eligible scans | Purpose |
| --- | ---: | ---: | --- |
| Training | 707 | 1,408 | Fit both new stages jointly |
| Validation | 163 | 323 | Choose epoch and decoding settings |
| Test | 218 | 432 | Compare with the high-resolution A1 control |

The targets are the continuous Manual-A1 LI and MA coordinates at original image columns. The loss ignores unlabelled and padded columns. For each stage we add smooth L1 error (transition at 0.3 pixels) and five times the continuous interval Dice loss. We average over valid columns within each scan and then across scans. The coarse loss has weight 0.35 and the final loss has weight 1.

Training uses AdamW with batches of 16, a cosine learning-rate schedule from 0.002 to 0.00006, and exponential weight averaging with decay 0.96. We augment with horizontal flips, intensity gain and bias, and independent anchor shifts of up to two rows. During inference we average original and mirrored predictions.

We rank [epochs](subpixel/epochs.jsonl) by native-grid validation Dice with full correction and Gaussian smoothing of seven columns. At the best epoch we compare [96 combinations](subpixel/selection.json) of correction strength, smoothing and thickness scale. The validation ablations use identical decoder settings to isolate the two stages.

### How much did the fine stage add?

Epoch 13 of 18 gave the highest validation Dice before calibration. Validation selected 75% of the learned correction, Gaussian smoothing with a standard deviation of 12 native columns and a thickness multiplier of 1.02.

| Validation prediction with the same decoder | Mean Dice |
| --- | ---: |
| Initial interfaces with smoothing and thickness adjustment | 85.430% |
| Add coarse correction | 85.488% |
| Add fine correction | 85.561% |

The second stage contributed 0.073 percentage points on validation. This is an ablation of a jointly trained model using settings selected for the complete network. The test comparison below uses the previous control with its own published settings.

## Evaluation

We rerun the [A1 control](../models/observer_control.pt) and [subpixel checkpoint](../models/subpixel.pt) on identical initial curves. Each scan contributes overlap scores only on the shared A1 span. An integer row belongs to the strip when it lies between the continuous edges, including either endpoint. Boundary errors use the continuous traces directly. Thickness error measures the absolute difference in vertical LI–MA separation at each column multiplied by verified pixel spacing.

We average sides within each participant before calculating cohort means. The [summary](subpixel/summary.csv) uses `previous` for the control and `refined` for the new model. Differences are new minus control. Intervals use 5,000 paired participant bootstrap draws with seed 42. They describe variability across participants for these weights and exclude variation from retraining. We have used this cohort for earlier CARVE comparisons, so the results are internal research estimates. External and clinical validation remain open.

## Reproduce the experiment

Install the [project dependencies](../README.md#run-the-project) and obtain the original CUBS v1 ZIP. Run from the repository root with fresh output directories. Skip existing caches only if they match the [recorded release](subpixel/run.json).

```bash
python scripts/prepare_full.py CUBS.zip --origin 0 --out runs/cohort
python scripts/cache_profiles.py CUBS.zip --cache runs/cohort --out runs/strips
python scripts/cache_observers.py CUBS.zip --cache runs/strips --out runs/observers
python scripts/cache_subpixel.py CUBS.zip --cache runs/observers --out runs/subpixel
python scripts/compare_subpixel.py CUBS.zip --cache runs/subpixel --observers runs/observers --checkpoint models/subpixel.pt --out runs/sub_eval
```

To retrain the new stages, keep the upstream weights fixed and run these commands. Numerical results can vary with hardware and library builds.

```bash
python scripts/train_subpixel.py --cache runs/subpixel --out runs/sub_fit
python scripts/select_subpixel.py --cache runs/subpixel --model runs/sub_fit/best.pt --out runs/sub_select
python scripts/compare_subpixel.py CUBS.zip --cache runs/subpixel --observers runs/observers --checkpoint runs/sub_select/subpixel.pt --out runs/sub_retrained
```
