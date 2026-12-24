# Can a global wall path recover a missed segment?

The [error audit](geometry.md) identified a failure mode in the native refiner. If the initial curves follow another echo, the sampled strips can omit the true wall altogether. This experiment searches the entire scan for a second candidate and samples the original image again around that candidate.

## Results

The locked recovery pipeline reached **85.86% mean test Dice**, up 0.148 percentage points from the [geometry checkpoint](geometry.md). The paired 95% bootstrap interval was +0.003 to +0.370 points across 5,000 participant resamples with seed 42. Dice rose for 121 participants and fell for 97. The 90% mean target remains open.

| Metric | Geometry | Recovery |
| --- | ---: | ---: |
| Dice | 85.71% | 85.86% |
| IoU | 75.42% | 75.60% |
| Precision | 83.99% | 84.14% |
| Recall | 88.81% | 88.94% |
| Mean absolute centre error (px) | 1.020 | 0.972 |
| Mean absolute thickness error (mm) | 0.1494 | 0.1485 |
| Participants above 90% Dice | 33 | 30 |

**The gain was concentrated in a few cases.** The geometry model's worst scan rose from 43.85% to 85.89% Dice. Mean absolute centre error on that scan fell from 18.19 to 0.49 pixels. Removing that participant in a descriptive sensitivity check reduces the mean gain to 0.052 percentage points. The ten lowest scans ranked by the control averaged 64.12% before recovery and 69.63% after it. These scan subsets were identified after scoring and cannot estimate general improvement. Earlier work on this same test cohort motivated the recovery design, so an independent evaluation is still needed.

**Which branch helped?** Epoch 15 won on validation. Native validation Dice was 85.568% for the control, 85.611% using the global candidate alone and 85.613% with recovery. Validation chose a threshold of two locator rows and a minimum global weight of 75%. This means most columns already use a blend. The trigger increases the global weight toward 100%. A trigger occurred somewhere in every scan, but only 23 of 432 scans had a trigger inside the A1 span. The flag alone is a poor scan-level quality indicator.

On test, using the global candidate everywhere yielded 85.87% Dice. Applying the gate with zero global contribution elsewhere yielded 85.82%. We kept the validation-selected configuration for the release. These results do not establish an advantage for gating over the global candidate alone.

[Paired metrics](recovery/summary.csv) · [Branch comparisons](recovery/branches.csv) · [Distribution](recovery/distribution.csv) · [Run and hashes](recovery/run.json)

## Method

1. **Full-frame localization.** The [feature pyramid](../src/pyramid.py) packs each 4 × 4 patch of the 256 × 320 input into channels and adds a depth coordinate. Four encoder levels produce grids of 64 × 80, 32 × 40, 16 × 20 and 8 × 10. Following [Lin et al.](https://arxiv.org/abs/1612.03144), lateral projections and top-down additions return coarse context to the finest level. A pixel shuffle restores a score for every input pixel.
2. **Global path.** Both locators run on the image and its horizontal mirror. We average aligned logits within each model, then mix probabilities from the pyramid (60%) and the original locator (40%). [Dynamic programming](../src/recovery.py) finds the largest accumulated depth-smoothed evidence across the image, subtracting 0.32 for each vertical step. A path can move at most one grid row per column. We retain a band of seven rows on each side and add a weak Gaussian floor to bridge gaps.
3. **Independent resampling.** The original and constrained maps each drive calibrated profile extraction, the interface models and the same native geometry checkpoint. This gives two ordered LI and MA predictions at every native column.
4. **Automatic recovery.** A column triggers when the original centre deviates from the global path by more than the validation threshold and local smoothed evidence exceeds 0.15. We expand the trigger by eight native columns on each side and smooth it with a Gaussian of standard deviation four columns. The resulting weight shifts the prediction toward the second pair of curves. The same weight applies to both boundaries so they stay ordered. The CSV trigger flag records the decision before expansion and smoothing.

A strong competing echo can still mislead both locators. The continuity constraint can cut across sharp bends. The model produces full-width curves, but only columns traced by A1 contribute to overlap. There is no inference-time manual region selection.

## Training protocol

The [CUBS v1 archive](https://data.mendeley.com/datasets/fpv535fss7/1) from [Meiburger et al.](https://doi.org/10.1016/j.ultrasmedbio.2021.03.022) contains 2,176 scans from 1,088 participants. We kept the original exclusions (13 scans) and participant split. All 1,408 eligible training scans contributed to the new pyramid. We used 323 validation scans and 432 test scans from 218 held-out participants.

We trained the new pyramid from scratch with AdamW for 16 epochs using batch size 16, seed 42 and cosine learning-rate decay. The loss combines soft Dice, a depth distribution loss and weighted binary cross-entropy on annotated pixels. The previous models remain frozen. The [epoch log](recovery/epochs.jsonl) records validation overlap on the resized locator grid. We selected the epoch by this score, then compared [30 recovery settings](recovery/selection.json) using native-grid validation Dice. The final test score uses native rows between continuous LI and MA estimates, averaging eligible sides within each participant before averaging participants.

For literature context, a [CUBS preprint](https://arxiv.org/abs/2605.14949) reports 79.30% LI–MA mask Dice. Its protocol differs from this experiment. We could not verify a published 90% result using the same split, target, annotated span and participant weighting.

## Reproduce

Install the [project dependencies](../README.md#run-the-project) and use fresh directories. The released weights require the matching locator, interfaces and geometry checkpoints.

```bash
python scripts/prepare_full.py CUBS.zip --origin 0 --out runs/cohort
python scripts/evaluate_recovery.py compare CUBS.zip --cache runs/cohort --checkpoint models/pyramid.pt --out runs/pyr_eval
```

For a new training run, use the same cohort cache and run the following commands.

```bash
python scripts/train_full.py --cache runs/cohort --pyramid --threads 5 --epochs 16 --out runs/pyramid_fit
python scripts/evaluate_recovery.py select CUBS.zip --cache runs/cohort --checkpoint runs/pyramid_fit/best.pt --out runs/pyr_select
python scripts/evaluate_recovery.py compare CUBS.zip --cache runs/cohort --checkpoint runs/pyr_select/pyramid.pt --out runs/pyr_retrained
```
