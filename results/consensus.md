# Does learning from unlabelled ultrasound and multiple readers improve Dice?

The new refinement stage reached **85.873% mean A1 Dice**, compared with **85.860%** for [pyramid recovery](recovery.md). The paired gain was 0.012 percentage points, with a 95% bootstrap interval from −0.031 to +0.054 points. The data support a small reduction in thickness error. They leave the effect on Dice uncertain.

## What changed on the held-out scans?

| Metric | Recovery | Pretrained consensus |
| --- | ---: | ---: |
| Mean Dice | 85.860% | 85.873% |
| IoU | 75.60% | 75.62% |
| Precision | 84.14% | 84.49% |
| Recall | 88.94% | 88.57% |
| Mean absolute vertical thickness error | 0.1485 mm | 0.1473 mm |
| Participants above 90% Dice | 30 | 34 |

Dice improved for 116 participants and decreased for 102. The new model predicted slightly less area, gaining precision and losing recall. The 90% cohort target remains open. We scored the A1-aligned output on exactly the same annotated columns, using native integer rows between the two continuous traces. The second output estimates a reader mean and has a separate evaluation.

We included all 2,176 scans from [CUBS v1](https://data.mendeley.com/datasets/fpv535fss7/1) by [Meiburger et al.](https://doi.org/10.1016/j.ultrasmedbio.2021.03.022) in the eligibility check. After the existing 13 exclusions, the fixed participant split yielded 1,408 training scans, 323 validation scans and 432 test scans. We averaged sides within each of 218 test participants, then weighted participants equally. The paired interval uses 5,000 participant bootstrap samples with seed 42. The repeated use of this cohort for CARVE experiments limits generalization. Intervals exclude variation due to retraining.

[Paired scores](consensus/summary.csv) · [Distribution](consensus/distribution.csv) · [Run and hashes](consensus/run.json)

## What the encoder learns

For each training scan, each epoch samples a random 32-row strip across the 320-column resized image. Each 4 × 8 block has a 40% probability of being hidden. A 1D convolutional encoder with dilated residual blocks sees the masked intensities and visibility indicators. Its decoder reconstructs the hidden pixels using mean absolute error. The [training error](consensus/pretrain.jsonl) fell from 0.158 to 0.062 on a 0–1 scale over 12 epochs. This measures reconstruction on training data. No contour labels, validation images or test images enter that optimization.

We discard the reconstruction decoder and fine-tune the [encoder](../models/encoder.pt) on native-resolution profiles centred on the frozen recovery output. The input also includes predicted thickness, pixel spacing and normalized depth. We perturb the sampling centre, thickness and gain during training. The [model](../src/consensus.py) predicts separate centre shifts and positive thickness adjustments for A1 and the reader mean, plus a nonnegative disagreement estimate for each interface.

## How reader uncertainty enters the model

First average the available A1 sessions at each column. Then give each distinct reader with paired LI and MA coordinates one vote. At least two readers are required for the consensus and disagreement losses. We never fill missing annotations with zero. A1 still supplies direct supervision wherever its original pair is available.

Disagreement is the mean absolute distance between distinct reader pairs per interface in millimetres. Let $u$ denote the average of the two interface disagreements. During training the consensus weight is $\max(0.25,1/(1+u/0.2))$. The objective adds the A1 boundary loss, 0.65 times the weighted consensus loss and 0.30 times a smooth L1 loss on disagreement. Each boundary loss combines smooth L1 coordinate error and continuous interval Dice loss.

At prediction time the selected reader-mean fraction is $0.35/(1+\hat{u}/0.2)$, using predicted disagreement only. We apply half of the combined correction to the recovery curves and smooth with a Gaussian standard deviation of 12 columns. The raw consensus coordinates and disagreement outputs remain separately available.

**Disagreement estimates have limited value for ranking scans.** On 429 test scans with shared columns, predicted mean disagreement varied only from 0.128 to 0.130 mm across four quartiles of predicted disagreement. Observed quartile means ranged from 0.153 to 0.172 mm and did not increase consistently. The model understates reader variability. These estimates should not be used as calibrated confidence scores. The raw consensus head's mean absolute boundary error against the reader mean was 0.0915 mm, compared with 0.0923 mm for recovery on those same columns.

[Reader mean errors](consensus/reader_mean.csv) · [Scan-level disagreement quartiles](consensus/disagreement.csv)

## Did pretraining help?

All three supervised runs used 12 epochs, the same frozen upstream predictions, seed 42 and the same A1 validation metric. We selected each epoch using a fixed half correction and six-column smoothing, then searched correction strength, smoothing and thickness scale. Multi-reader runs additionally searched the consensus fraction.

| Validation configuration | A1 Dice | Logs |
| --- | ---: | --- |
| Frozen recovery | 85.6133% | [Selection](recovery/selection.json) |
| Pretrained, A1 only | 85.6188% | [Epochs](consensus/single.jsonl) · [Settings](consensus/single.json) |
| Random initialization, multi-reader | 85.6240% | [Epochs](consensus/scratch.jsonl) · [Settings](consensus/scratch.json) |
| Pretrained, multi-reader | 85.6242% | [Epochs](consensus/epochs.jsonl) · [Settings](consensus/selection.json) |

The pretrained multi-reader model selected epoch 1. Its advantage over random initialization was negligible. We retained the requested combination for the primary comparison and evaluated the two controls on validation only. This single-seed study cannot establish a separate benefit from pretraining.

## Reproduce

Install the [project dependencies](../README.md#run-the-project), obtain the original ZIP and use the released upstream weights. Create the cohort once. Use fresh output folders.

```bash
python scripts/prepare_full.py CUBS.zip --origin 0 --out runs/cohort
python scripts/compare_consensus.py CUBS.zip --cache runs/cohort --out runs/consensus_release
```

To retrain the new stage and the controls, run the following commands. The training script verifies that the pretraining case list matches the supervised training split using a digest.

```bash
python scripts/pretrain_ultrasound.py --cache runs/cohort --out runs/masked
python scripts/cache_consensus.py CUBS.zip --cache runs/cohort --out runs/votes
python scripts/train_consensus.py --cache runs/votes --encoder runs/masked/encoder.pt --out runs/consensus_fit
python scripts/select_consensus.py --cache runs/votes --model runs/consensus_fit/best.pt --out runs/consensus_sel
python scripts/train_consensus.py --cache runs/votes --encoder runs/masked/encoder.pt --single --out runs/single_fit_ssl
python scripts/train_consensus.py --cache runs/votes --out runs/scratch_fit_ssl
python scripts/select_consensus.py --cache runs/votes --model runs/single_fit_ssl/best.pt --out runs/single_sel_ssl
python scripts/select_consensus.py --cache runs/votes --model runs/scratch_fit_ssl/best.pt --out runs/scratch_sel_ssl
```

To score fresh weights, put the newly selected `consensus.pt` alongside copies of `farwall.pt`, `interfaces.pt`, `geometry.pt` and `pyramid.pt` in a separate directory and pass it to `compare_consensus.py` with `--models`. The fine-tuned checkpoint already contains the encoder.
