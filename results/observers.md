# Does multi-observer supervision improve far-wall segmentation?

**Mean test Dice reached 85.55%.** The earlier calibrated model scored 85.46%, and the matched A1-only control scored 85.56%. The difference between the two new models is too small to support a Dice benefit from extra annotations. Neither reached 90%.

## Paired comparison

| Model | Dice | IoU | Precision | Recall | Predicted / expert area |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Calibrated baseline](interfaces.md) | 0.8546 | 0.7502 | 0.8352 | 0.8884 | 1.084 |
| [Native columns, A1 only](observers/single.csv) | 0.8556 | 0.7519 | 0.8384 | 0.8870 | 1.077 |
| [Native columns, multi-observer](observers/multi.csv) | 0.8555 | 0.7517 | 0.8379 | 0.8872 | 1.078 |

The multi-observer model improved Dice for 144 subjects and reduced it for 74 relative to the baseline. Its mean gain was **0.090 percentage points** (95% paired bootstrap interval 0.021 to 0.149). Compared with the [matched A1-only control](observers/multi_vs_single.csv), the difference was **−0.014 percentage points** (−0.035 to +0.006). The control is useful because it also receives the new architecture, higher sampling density, profile shifts and smoothing. This comparison tests the combined effect of extra sessions, disagreement weighting and the auxiliary loss.

Every model used the same 432 test scans from 218 participants, the same zero-based coordinate assumption, and the same Manual-A1 column mask. We averaged eligible sides within each participant and resampled paired participants 5,000 times with seed 42. Test labels entered the overlap calculation only. This cohort has appeared in prior CARVE comparisons. Independent external validation remains open.

## What the network learns

The first two stages are frozen. For each of 1,408 training scans, we take 49 samples at 0.0375 mm intervals around each predicted interface at every original column. The range is ±0.9 mm. No reference coordinates define the sampling windows. The previous stage used 320 columns and 0.075 mm sampling. The additional samples interpolate existing intensities.

Each head predicts a centre shift and a log thickness adjustment relative to the prior boundaries. The supervised target is the two-component displacement in mm. Training masks untraced columns, crossing boundaries, incomplete trace pairs and missing sessions. The four session losses are smooth L1 with a 0.025 mm transition and coefficients 1, 0.25, 0.25 and 0.12 for A1, repeat A1, A2 and A3 respectively.

For each boundary and column we first average available A1 sessions, then compute the mean absolute pairwise distance $d$ between distinct readers. The displacement loss is weighted by $\max(0.3, 1/(1+d/0.25))$ and normalized by the sum of weights for each session. If only one reader is available the weight is one and the disagreement loss is masked. A separate smooth L1 loss with transition 0.05 mm and coefficient 0.3 trains the two positive disagreement outputs.

All 2,176 images in [CUBS v1](https://doi.org/10.17632/fpv535fss7.1) were considered. The [previous eligibility rules](full.md) removed 13 unusable primary traces. The training, validation and test partitions contained 707, 163 and 218 participants respectively. No auxiliary reader traces were loaded for test scans. The unused right padding in narrower scans has no labels.

### Selection on 323 validation scans

Four 18-epoch CPU runs used seed 42, batch size 32 and AdamW with cosine decay from 0.0015 to 0.00004. We selected epochs by subject-average native-grid Dice. In the shifted runs each sampling window moved independently by up to four profile steps during training, with corresponding changes to the target offsets. The decoder grid tested 64 combinations of residual weight, lateral smoothing and thickness scale on the validation set.

| Training run | Selected epoch | Validation Dice after tuning |
| --- | ---: | ---: |
| [Multi-observer](observers/multi.json) | 3 | 0.85493 |
| [Multi-observer with shifts](observers/jitter.json) | 13 | 0.85507 |
| [A1 only](observers/single.json) | 3 | 0.85499 |
| [A1 only with shifts](observers/jc.json) | 10 | 0.85522 |

The released models both use shifts during training, a 0.25 residual weight, Gaussian smoothing with a 12-column standard deviation and a thickness multiplier of 1.0. The matched shifted A1 control was added after an initial comparison with the unshifted control to isolate supervision more closely. The selected multi-observer model stayed fixed.

## How reliable is the disagreement estimate?

We ranked validation columns by predicted disagreement separately for each interface. Each group contains roughly 20,950 eligible columns. These are descriptive column counts. Adjacent columns are correlated.

| Interface | Lowest quartile, predicted / observed | Highest quartile, predicted / observed |
| --- | ---: | ---: |
| LI | 0.126 / 0.140 mm | 0.141 / 0.204 mm |
| MA | 0.130 / 0.141 mm | 0.137 / 0.182 mm |

Higher predictions generally identified higher disagreement, but the model underestimated its magnitude. The outputs can help prioritize visual review. They do not provide calibrated error bounds. See [all quartiles](observers/disagreement.csv).

## Reproduce the experiment

Install the [pinned dependencies](../README.md#run-the-project) and obtain the [public CUBS ZIP](https://data.mendeley.com/datasets/fpv535fss7/1). Data credit goes to [Meiburger et al., 2021](https://doi.org/10.1016/j.ultrasmedbio.2021.03.022). Use the released upstream checkpoints. Skip commands whose output folders already exist and match the same release.

```bash
python scripts/prepare_full.py CUBS.zip --origin 0 --out runs/cohort
python scripts/score_full.py CUBS.zip --cache runs/cohort --checkpoint models/farwall.pt --out runs/full_eval
python scripts/cache_profiles.py CUBS.zip --cache runs/cohort --out runs/strips
python scripts/compare_interfaces.py CUBS.zip --cache runs/strips --checkpoint models/interfaces.pt --baseline runs/full_eval --out runs/paired
python scripts/cache_observers.py CUBS.zip --cache runs/strips --out runs/observers
```

To verify the released weights directly, run the following comparison. The [hashes](observers/run.json) identify the source archive and checkpoints.

```bash
python scripts/compare_observers.py CUBS.zip --cache runs/observers --previous runs/paired --multi models/observers.pt --single models/observer_control.pt --out runs/matched_observers
```

To retrain the matched models, run the commands below. To reproduce the unshifted ablations, omit `--jitter` and choose fresh output folders. Never use a control checkpoint for disagreement estimates because its auxiliary outputs are untrained.

```bash
python scripts/train_observers.py --cache runs/observers --out runs/jitter --jitter
python scripts/train_observers.py --cache runs/observers --out runs/jitter_control --single --jitter
python scripts/select_observers.py --cache runs/observers --model runs/jitter/best.pt --out runs/sel_jitter
python scripts/select_observers.py --cache runs/observers --model runs/jitter_control/best.pt --out runs/sel_jc
python scripts/compare_observers.py CUBS.zip --cache runs/observers --previous runs/paired --multi runs/sel_jitter/model.pt --single runs/sel_jc/model.pt --out runs/retrained
```
