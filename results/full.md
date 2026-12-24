# Full CUBS far-wall study

How much of the pilot’s low Dice came from predicting too much wall, and would a model with more spatial context do better?

## What went wrong

We reloaded the original zero-based pilot checkpoint on its 12 validation images. Across annotated columns, the expert wall occupied **2.08%** of pixels. The network found **93.97%** of wall pixels but its precision was **23.05%**. It predicted **4.56 times** the expert area on average. This explains how a model that found most of the wall could have a mean Dice of just **0.3632**. The percentages are scan means, so their harmonic mean need not equal mean Dice.

The original network saw small overlapping windows. A window through another bright structure could look like a wall without the context of the rest of the artery. The pilot also used only 64 training images, eight epochs and a fixed decision threshold. These are hypotheses about why false positives occurred. The control below tests the changes together.

## Native-resolution test results

| Method | All 218 subjects | Original 24 left scans | 194 additional subjects | Precision | Recall | Predicted / expert area |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pilot residual U-Net | 0.3338 | 0.3531 | 0.3323 | 0.2055 | 0.9713 | 5.27 |
| New model on pilot data | 0.7026 | 0.7323 | 0.6997 | 0.5604 | 0.9777 | 1.85 |
| Full model at 0.5 | 0.8143 | 0.8199 | 0.8135 | 0.7187 | 0.9583 | 1.38 |
| Full model at 0.7 | **0.8390** | **0.8364** | **0.8386** | **0.7854** | 0.9166 | **1.20** |

The first three numerical columns show mean Dice. Precision, recall and area ratios refer to the full test group. The original 24-scan comparison includes only the left scan for each pilot subject. The full group also includes 23 eligible right scans from those same subjects.

Mean Dice increased by **0.5052** (paired 95% interval 0.4964 to 0.5140) over the original model. The largest gain was already visible on the small training set. Additional data and updates improved the result further. Moving the cutoff from 0.5 to 0.7 removed more false positives at the cost of lower recall. The remaining 1.20 area ratio suggests some oversegmentation persists.

**How to read this comparison.** The pilot is method A from the [initial study](README.md). The control uses the new model on the exact same 64 left training scans and 12 validation scans with the same total budget of 128 optimizer updates. Both runs select the best validation epoch, so their selected checkpoints can have different numbers of updates. Changing architecture, loss, preprocessing and training settings together prevents attributing the gain to one change. The full training run also increases both training data and updates.

The new models learn from images alone at inference. For evaluation, we restore probabilities to the original raster with bilinear interpolation before thresholding. All models use the same Manual-A1 reference, with unknown columns excluded from scoring. The report gives each subject equal weight after averaging their eligible sides. The [aggregate results](full.csv) include the original 24 left scans, all 218 test subjects and the 194 subjects outside the pilot test group. The paired 95% intervals use 5,000 subject bootstrap resamples with seed 42. These intervals do not capture uncertainty across seeds, annotators or hospitals.

## Cohort and model selection

We used [CUBS v1](https://doi.org/10.17632/fpv535fss7.1), credited to [Meiburger et al.](https://doi.org/10.1016/j.ultrasmedbio.2021.03.022). We checked both sides of all 1,088 participants. Thirteen of 2,176 scans failed the shared-domain or noncrossing contour rules. The original participant split was fixed before eligibility filtering. All 2,163 remaining scans contributed to exactly one partition.

| Partition | Subjects | Scans |
| --- | ---: | ---: |
| Training | 707 | 1,408 |
| Validation | 163 | 323 |
| Test | 218 | 432 |

The [model](../src/farwall.py) keeps the whole scan width. It scales images to 256 × 320, skips the top quarter and uses pixel unshuffle to retain fine structure in feature channels. The fixed depth range follows the training contours and can fail on scans with different framing. A depth coordinate provides spatial context. Augmentation uses lateral flips, small depth shifts, gain, gamma, brightness and noise.

Training combines soft Dice, weighted binary cross-entropy and a column-wise loss that makes candidate depths compete. Bilinear target resizing retains fractional occupancy. Columns without complete labels are ignored. We used AdamW with cosine decay from 0.002 to 0.0001, batch size 16, and seed 42. Training ran on CPU using Python 3.12 and PyTorch 2.8.

At each epoch we evaluated raw probabilities and an optional band that retains predictions within eight resized pixels of a locally smoothed peak. We selected a threshold from 0.3 through 0.7 in steps of 0.1 by mean validation subject Dice on the resized grid. The [training history](epochs.jsonl) records this selection. The full model trained for 20 epochs and selected epoch 12 with raw probabilities at 0.7. The control selected epoch 30 of 32 with the band at 0.7. Neither uses CGBPE. The [full checkpoint](../models/farwall.pt) has SHA-256 `16076e13257f2489123be2503da755f6c867307e099cd8747a0471b349f2a8a2`.

The original coordinate origin remains uncertain. We kept the pilot’s zero-based convention for every model in this comparison. The study evaluates internal 2D segmentation within traced columns. It cannot establish performance outside the annotated span, external generalization, clinical accuracy or 3D wall-volume accuracy. The model can produce false positives outside the reviewed columns.

## Reproduce

Follow the [installation instructions](../README.md#run-the-project) and download the public v1 ZIP. Keep the original archive intact. Commands run from the project root and write private data under ignored `runs/` folders. The published checkpoint uses the same archive checksum as the [pilot](README.md).

```bash
python scripts/prepare_full.py CUBS.zip --origin 0 --out runs/cohort
python scripts/train_full.py --cache runs/cohort --out runs/full --epochs 20
python scripts/score_full.py CUBS.zip --cache runs/cohort --checkpoint runs/full/best.pt --out runs/full_eval
```

To evaluate the published weights, replace `runs/full/best.pt` with `models/farwall.pt`. Use the same archive and preparation settings. The cache signature covers the images, labels and subject assignments. Add `--resume` to interrupted training with the original arguments.

To reproduce the matched comparisons, regenerate the pilot from scratch if needed, then run the control and export the table.

```bash
python scripts/cubs_pilot.py CUBS.zip --origin 0 --out runs/real0
python scripts/score_full.py CUBS.zip --cache runs/cohort --checkpoint runs/real0/model/best.pt --pilot-split runs/real0/split.csv --out runs/baseline --threads 3
python scripts/train_full.py --cache runs/cohort --pilot-split runs/real0/split.csv --epochs 32 --threads 3 --out runs/control
python scripts/score_full.py CUBS.zip --cache runs/cohort --checkpoint runs/control/best.pt --threads 3 --out runs/control_eval
python scripts/compare_full.py --baseline runs/baseline --control runs/control_eval --optimized runs/full_eval --pilot-split runs/real0/split.csv --out runs/full.csv
```

To rerun the pilot diagnosis, use the baseline scoring command with `--split val` and a fresh output folder. Average the rows corresponding to the original pilot validation cases. The area ratio divides the predicted positive count by the reference positive count inside the annotated domain. An empty prediction receives precision zero.
