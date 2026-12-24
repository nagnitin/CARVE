# Direct tracing with a column transformer

Can a single network learn where the far wall sits and how thick it is without a separate locator? The [116,325-parameter transformer](../src/columns.py) scored **84.87%** on CUBS v1. The [high-resolution A1 control](../models/observer_control.pt) remains ahead by **0.70 percentage points**. Neither reached 90%.

## What changed on the same participants?

| Metric | A1 control | Transformer | Paired change, percentage points (95% CI) |
| --- | ---: | ---: | ---: |
| Dice | 85.56% | 84.87% | −0.70 (−1.03 to −0.41) |
| IoU | 75.19% | 74.23% | −0.96 (−1.36 to −0.58) |
| Precision | 83.84% | 84.00% | +0.16 (−0.18 to +0.49) |
| Recall | 88.70% | 87.11% | −1.58 (−2.03 to −1.18) |

The transformer improved Dice for 78 participants and lost ground for 140. It predicted less area on average (1.058 times the annotated area versus 1.077). The small gain in precision came with a larger loss in recall. A plausible source of imprecision is interpolation from 64 lateral positions across the native image. This comparison also changes the sampling strategy and inputs, so it cannot isolate the effect of attention or resolution.

We scored the inclusive integer rows between the predicted interfaces at native resolution, restricted to columns annotated by Manual-A1. We averaged sides within participant, then participants equally. Intervals use 5,000 paired participant bootstrap draws with seed 42. Changes use unrounded values. They describe sampling variability for these checkpoints, excluding retraining variability. The same test cohort has informed previous CARVE experiments. These are internal research results with no external or clinical validation.

[Full metrics](columns/summary.csv) use `previous` for the A1 control and `refined` for the standalone transformer. The [run record](columns/run.json) identifies the data and weights. The evaluation reuses the control scores from the [matched observer experiment](observers.md) after checking archive and control hashes, scan IDs and participant pairing.

## From pixels to ordered curves

1. Normalize intensities, resize to 512 rows by 256 columns and retain rows 128 through 479. This fixed crop assumes CUBS-like framing and may miss walls elsewhere.
2. Embed 8 × 4 patches with a depth coordinate. Four residual convolution blocks mix nearby patches with dilations 1, 2, 4 and 1.
3. For each of the 64 strips, pool 44 depth candidates using a softmax over their scores. A candidate predicts an offset from its depth anchor and a positive half-thickness. Keep the pooled features, centre, radius, peak weight and depth dispersion.
4. Two four-head attention layers adjust the centre and rescale the radius across strips. Interpolate the ordered LI and MA curves to the original pixel grid. The [checkpoint](../models/columns.pt) operates independently of earlier CARVE weights and requires no spacing for pixel predictions.

The loss combines cross-entropy against a Gaussian depth target, candidate boundary regression (weight 0.20), log-transformed smooth L1 error on the final boundaries (0.55) and continuous interval Dice loss (1.6). Only paired A1 vertices interpolated within both annotated spans contribute. This model does not estimate reader disagreement.

## Full-cohort protocol

We processed all 2,176 scans from 1,088 participants in [CUBS v1](https://data.mendeley.com/datasets/fpv535fss7/1) by [Meiburger et al.](https://doi.org/10.1016/j.ultrasmedbio.2021.03.022). The existing eligibility checks excluded 13 scans. Both sides stayed together under the seed-42 split.

| Partition | Participants | Eligible scans | Use |
| --- | ---: | ---: | --- |
| Training | 707 | 1,408 | Fit weights from scratch |
| Validation | 163 | 323 | Select epoch and decoder |
| Test | 218 | 432 | Compare frozen predictions |

We ran AdamW for [24 epochs](columns/epochs.jsonl) with batches of 16, a one-cycle learning rate peaking at 0.0015 and exponential weight averaging (0.98). Augmentations included lateral flips, vertical shifts, intensity changes and noise. Epoch 24 gave the highest direct validation Dice at 84.56%.

We compared [144 validation settings](columns/validation.json) across view averaging, smoothing, thickness and vertical bias. Averaging the original and mirrored views for each shift from −4 through +3 resized pixels gave 84.68% after alignment. The selected decoder uses no smoothing, thickness change or bias. It costs 16 forward passes per image.

## Reproduce the comparison

Install the [project dependencies](../README.md#run-the-project). For the paired evaluation, generate `runs/matched_observers` using the [released control instructions](observers.md#reproduce-the-experiment). Training the transformer itself needs only the source ZIP. Use fresh output directories.

```bash
python scripts/cache_columns.py CUBS.zip --out runs/columns
python scripts/compare_columns.py CUBS.zip --cache runs/columns --baseline runs/matched_observers --checkpoint models/columns.pt --out runs/column_eval
```

To retrain, use the same cache and run the following commands. Numerical results can vary across processors and PyTorch builds.

```bash
python scripts/train_columns.py --cache runs/columns --out runs/column_fit
python scripts/select_columns.py --cache runs/columns --model runs/column_fit/best.pt --out runs/column_select
python scripts/compare_columns.py CUBS.zip --cache runs/columns --baseline runs/matched_observers --checkpoint runs/column_select/columns.pt --out runs/column_retrained
```
