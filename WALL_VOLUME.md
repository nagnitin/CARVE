# Measuring 3D carotid wall volume

The question is how much a contour discrepancy changes the measured wall volume and where it occurs. A shift of the entire vessel can reduce Dice while preserving volume. Equal and opposite errors in two slices can also cancel. CARVE therefore saves both **signed volume error** and **the volume of voxels on which the two wall masks disagree**.

## Prepare a calibrated study

Use a single release of authorized 3D ultrasound scans with independently reviewed, filled binary masks. The LIB interior contains the lumen. The MAB interior includes the lumen and wall. Check the registration in a multiplanar viewer and record the observer, side, visit and field of view locally. An expert must determine the division between the common carotid artery (CCA) and bifurcation before seeing prediction errors.

Use one row per scan in the [training template](data/templates/wall3d_manifest_template.csv). Paths are relative to the manifest. Keep inputs under `data/wall3d/` and use pseudonymous identifiers.

| Field | Meaning |
| --- | --- |
| `case_id`, `subject_id` | Unique scan and stable participant ID across visits and sides |
| `image`, `lib`, `mab` | Ultrasound and two filled masks on the same grid |
| `split_index` | First zero-based slice of the second region along array axis 2 |
| `cca_side` | `low` for CCA before that index, `high` for CCA from that index onward |
| `annotation`, `modality` | `manual` and `US` for the reference |
| `expert`, `release` | Pseudonymous reader code and dataset version |
| `split` | Leave blank to split by participant or provide complete train, val and test assignments |

For example, `split_index=30` and `cca_side=low` assign slices 0 through 29 to the CCA. This assumes a single transition and a volume cropped to those two anatomical regions. Exclude downstream anatomy outside that field. Every retained slice must have reviewed background, lumen and wall. Multiple lumens can share a slice. The loader cannot establish anatomy or authenticate reader approval.

Use NIfTI in millimetres with a valid spatial transform, or NPZ containing `data` and a 4×4 `affine_mm`. The reader rejects missing calibration, sheared grids, conflicting transforms, nonbinary masks and a lumen extending outside the MAB. Rasterize original contour lines under the study’s validated interpolation protocol before import. Avoid filling missing slices by assumption.

## Train and compare

After [installation](README.md#run-the-project), populate `data/wall3d_manifest.csv`. Run these commands from the repository root.

```bash
python scripts/make_splits.py --manifest data/wall3d_manifest.csv --out data/wall3d_split.csv --seed 42
python scripts/inspect_dataset.py --task wall3d --manifest data/wall3d_split.csv --out runs/wall3d_checks
```

Review the full original volumes, labels, inspection images and `checks.csv`. Resolve all errors. Keep participant assignments fixed. Train and tune on development data only.

```bash
python train.py --task wall3d --manifest data/wall3d_split.csv --config configs/experiment.yaml --out runs/wall3d
```

The residual U-Net learns background (0), wall (1) and lumen (2). The loss combines cross-entropy with soft Dice for the lumen, outer region and wall. Validation averages inner and outer Dice per scan, then across scans per participant and finally across participants. The model enforces set inclusion through its class representation. Anatomical continuity and wall thickness still need inspection.

After locking the configuration, compare all four methods on held-out subjects.

```bash
python compare.py --task wall3d --manifest data/wall3d_split.csv --checkpoint runs/wall3d/best.pt --out runs/wall3d_comparison
python scripts/paired_effects.py runs/wall3d_comparison/bifurcation/subjects.csv --metrics absolute_error_mm3 wall_dice --out runs/bifurcation_effects.csv
```

## Evaluate existing predictions

If predictions already exist, start with the [external template](data/templates/external_manifest_template.csv). Use one algorithm per file and add `pred_lib` and `pred_mab` for the predicted interiors. Include only independent test cases. The split field can be blank for a separate external cohort. An empty prediction remains a failure in the analysis.

```bash
python scripts/compare_volumes.py --manifest data/external.csv --out runs/external
```

## Interpret the outputs

- **Per scan.** `per_case_metrics.csv` has whole, CCA and bifurcation rows. Dice and surface Dice use unitless fractions. ASSD and HD95 use millimetres. The surface tolerance defaults to 1 mm. The calculation ignores the cut surface between the regions. Undefined distances remain missing.
- **Per slice.** `per_slice.csv` gives zero-based index, offset in mm along the acquisition axis and signed outer, inner and wall volume errors. The offset measures grid distance from slice zero, independent of vessel curvature.
- **Volume.** Multiply the wall voxel count by the product of the three spacings. Signed error is prediction minus reference. The MAB error minus the LIB error equals the wall error. Percent errors use expert wall volume as denominator. Regional signed errors add up to the whole-volume error. Absolute errors need not add up.
- **Summaries.** Model comparisons write separate `whole/`, `cca/` and `bifurcation/` directories. Summary intervals describe paired differences from A. The optional paired script isolates C minus A and D minus B. External evaluations write one summary with a region column and percentile intervals for the subject mean. Each analysis uses 2,000 bootstrap samples. Always check defined and paired counts.
- **Review.** The model comparison shows the slice with the most wall disagreement in each scan and method. Blue marks lumen and orange marks wall. These panels select errors for inspection. Use the full-volume results for reporting.

## Current evidence

The [tests](tests/test_wall3d.py) exercise file geometry, subject aggregation, perturbations, training, comparison and revised labels on simulated data. Clinical 3D validation still requires the paired expert inputs above. The workflow does not reproduce the Voxel-FCN or continuous max-flow of [Zhou et al.](https://doi.org/10.1109/TMI.2020.2975231).
