# How much do carotid contour errors change a measurement?

See the [calibrated refinement study](interfaces.md) and [first full-cohort comparison](full.md) for the trained far-wall models. This page records the initial pilot and the published CUBS methods.

We used [CUBS v1](https://doi.org/10.17632/fpv535fss7.1) for two separate comparisons. The first measures how closely CARVE segments a 2D far-wall strip. The second measures how published boundary estimates change the average thickness of that strip. Neither experiment supplies the paired 3D contours needed for vessel-wall volume.

## CARVE on 24 held-out subjects

| Assumed coordinate origin | A · U-Net | B · Smoothed | C · CGBPE | D · Both | C minus A, paired 95% interval |
| --- | ---: | ---: | ---: | ---: | --- |
| [Zero-based](origin_0.csv) | 0.3531 | 0.3386 | 0.3533 | 0.3389 | [+0.00025 (−0.00014 to +0.00060)](effects_0.csv) |
| [One-based](origin_1.csv) | 0.3498 | 0.3422 | 0.3497 | 0.3423 | [−0.00006 (−0.00048 to +0.00044)](effects_1.csv) |

The table shows mean test Dice. **Overlap was low for all four methods.** The change from selective refinement switched sign across the two coordinate conventions, and both intervals included zero. This pilot provides no clear evidence that CGBPE improves Dice. Before further tuning, verify the coordinate convention, audit failed predictions on development data and reserve independent subjects for confirmation. The linked effect files use paired subject resampling for each contrast. The general summary files draw sequential bootstrap samples across metrics, so the interval endpoints can differ slightly.

**Protocol.** We sorted 1,088 subject codes, shuffled with Python seed 42 and assigned 20% to test and 15% to validation using the same rounding and order as the full-cohort split script. Within each partition we took the first eligible left scans until we had 64 training, 12 validation and 24 test subjects. Two candidate scans failed contour geometry checks. The script records exclusions locally. This is a small exploratory subset of one public release.

The release README specifies mm per pixel but leaves the pixel origin unclear. We trained twice, once using the coordinates as supplied and once subtracting one from both axes. Both runs used the same subjects. We report both runs to show sensitivity to this choice. Neither convention has independent expert confirmation here.

We used eight epochs, a four-channel starting width, 192 × 256 patches, batch size four, AdamW at 0.001 and CPU inference at native resolution. Both runs selected epoch seven by validation subject Dice. The network uses the image only at inference. We scored the shared annotated columns of the two Manual-A1 traces, including background inside that span. Subject-level paired intervals use 2,000 percentile bootstrap resamples. The intervals describe this sample and omit variation across training seeds. Small changes across several secondary metrics should be treated as exploratory.

## Released computerized traces versus Manual-A1

| CUBS method | Eligible scans / 2,176 | Subjects | Mean absolute error of scan thickness (mm) | 95% interval (mm) | Mean pointwise absolute error (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNR_IT | 2,154 | 1,088 | 0.122 | 0.117–0.127 | 0.156 |
| INESCTEC_PT | 1,730 | 1,005 | 0.181 | 0.166–0.196 | 0.249 |
| POLITO_IT | 2,167 | 1,088 | 0.173 | 0.167–0.179 | 0.216 |
| TUM_DE | 2,168 | 1,088 | 0.113 | 0.109–0.118 | 0.159 |
| UCY_CY | 786 | 394 | 0.138 | 0.130–0.146 | 0.186 |

Local errors can cancel when averaged along the artery. For example, TUM_DE differed from the expert by 0.159 mm per column on average, but the mean absolute difference between whole-scan averages was 0.113 mm. Coverage and trace lengths vary by method. The rows describe different eligible samples and do not establish a ranking.

We linearly interpolated LI and MA traces at integer columns shared by all four curves, multiplied vertical differences by each scan’s calibration and compared MA minus LI. We excluded missing files, crossing or touching curves, and spans shorter than three sampled columns. We averaged scans within participant, then weighted participants equally. Intervals resample subjects 2,000 times with seed 42. The [aggregate CSV](cubs_reference.csv) includes separate LI and MA errors, signed thickness bias and local thickness errors in three equal-count horizontal sections. These sections are image positions, not anatomical labels. See [exclusion counts](cubs_exclusions.csv).

## Reproduce the study

Download the complete version 1 archive from [Mendeley Data](https://data.mendeley.com/datasets/fpv535fss7/1). Run the following after [setup](../README.md#run-the-project), replacing the archive path. Each command needs a fresh output location. Keep scan-level files local.

```bash
python scripts/cubs_reference.py CUBS.zip --out runs/reference
python scripts/cubs_pilot.py CUBS.zip --origin 0 --out runs/real0
python scripts/cubs_pilot.py CUBS.zip --origin 1 --out runs/real1
python scripts/paired_effects.py runs/real0/evaluation/subjects.csv --out runs/real0/effects.csv
python scripts/paired_effects.py runs/real1/evaluation/subjects.csv --out runs/real1/effects.csv
```

Archive SHA-256 for the downloaded ZIP was `537eeeb1bd50d7f91cce95a85a23ac1acc45e154afea7fedd46091b599c9ca25`. A repackaged ZIP may have a different checksum. The pilot used Python 3.12.16 and the repository’s pinned packages on Windows. The repository includes aggregate outputs only.

**Data credit.** Meiburger KM and colleagues, [Carotid Ultrasound Boundary Study (CUBS)](https://doi.org/10.1016/j.ultrasmedbio.2021.03.022), Ultrasound in Medicine and Biology, 2021.
