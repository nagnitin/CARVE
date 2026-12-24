# CARVE | Carotid Ultrasound Segmentation

How closely do automated carotid contours follow an expert’s tracing, and where do small boundary errors change the measurement? CARVE compares a **residual U-Net** with three ways of refining its predictions. We measure overlap and boundary distance on the same held-out subjects for each method.

**Project status.** All 20 Python tests passed on CPU with Python 3.12 and the pinned dependencies, including the NIfTI round-trip test. The separate dual-wall smoke test covered all 12 region and method combinations. It contains no trained checkpoints or held-out performance results on real scans. The central 3D question remains open. Measuring vessel-wall volume requires both the inner and outer artery boundaries on the same calibrated scan.

## Why overlap alone can be misleading

We simulated a straight tube with a 3 mm inner radius and a 4 mm outer radius. Increasing the outer radius by **0.25 mm** over the first 10 of 40 slices gave **98.4% outer-region Dice** and a **7.3% overestimate of wall volume**. Moving both boundaries sideways together preserved the volume even though the contours no longer aligned.

| Change to the synthetic tube | Inner Dice | Outer Dice | Wall volume error |
| --- | ---: | ---: | ---: |
| No change | 1.0000 | 1.0000 | 0 mm³ |
| Outer radius +0.25 mm over 10 slices | 1.0000 | 0.9840 | +32.5 mm³ |
| Outer radius +0.25 mm over all 40 slices | 1.0000 | 0.9388 | +130 mm³ |
| Inner radius +0.25 mm over all 40 slices | 0.9093 | 1.0000 | −110 mm³ |
| Both regions shifted sideways by 0.25 mm | 0.9433 | 0.9586 | 0 mm³ |

These values come from counting voxels in known shapes. No model or patient data entered this calculation.

<details>
<summary>Reproduce the table after installation</summary>

Run this Python code from the repository root. The reference wall occupies 445 mm³ on this grid.

```python
import numpy as np
from src.cain import classes, evaluate

row, col, z = np.indices((64, 64, 40))
r2 = (row - 32)**2 + (col - 32)**2
inner, outer = r2 <= 12**2, r2 <= 16**2
reference = classes(inner, outer)
for li, ma in [
    (inner, outer),
    (inner, r2 <= (16 + (z < 10))**2),
    (inner, r2 <= 17**2),
    (r2 <= 13**2, outer),
    (np.roll(inner, 1, axis=1), np.roll(outer, 1, axis=1)),
]:
    result = evaluate(classes(li, ma), reference, (0.25, 0.25, 0.5))
    print(result["lib"]["dice"], result["mab"]["dice"], result["vwv_error_mm3"])
```

</details>

## Run the project

**1. Install the dependencies.** Use Python 3.12. A CPU is enough for the synthetic tests.

```bash
git clone https://github.com/nagnitin/CARVE.git
cd CARVE
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate.bat` in Windows Command Prompt, `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux and macOS.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

**2. Try the four-class experiment.** This check creates temporary scans and contours, trains for one epoch and checks all 12 combinations of three regions and four methods.

```bash
cd dual_wall
python smoke.py
cd ..
```

**3. Open the viewer.** Run the following from the repository root and open [localhost](http://127.0.0.1:8765). The console starts without a dataset. For far-wall measurements, keep calibrated training images and matching `.txt` contours under `data/` and prepare `data/cubs_split.csv`. With Node.js installed, run `node tests/reference.test.js` to check the viewer’s reference logic.

```bash
python app.py
```

The viewer displays the manual far-wall measurement alongside image-based estimates. Use it to inspect traces. Its flags have no clinical validation.

## What we measure

| Experiment | Expert reference | What the model predicts |
| --- | --- | --- |
| CUBS · 2D | Far-wall lumen–intima and media–adventitia contours, or a verified wall mask | The strip between the two interfaces |
| [Dual-wall CUBS](dual_wall/README.md) · 2D | Four reviewed contours | Upper wall, lumen, lower wall and background |
| SegThy · 3D | Verified common carotid labels in an ultrasound volume | One binary carotid region |

We report each experiment separately. A 2D strip measures only part of the wall. A single 3D mask cannot distinguish the wall from the lumen.

## How the comparison works

Each method starts from the same checkpoint. The model never sees the expert mask during inference.

| Method | First prediction | Refinement |
| --- | --- | --- |
| A | Residual U-Net | None |
| B | Residual U-Net | Gaussian smoothing of class probabilities |
| C | A | Selective boundary refinement (CGBPE) |
| D | B | CGBPE with smoothing on both passes |

[CGBPE](src/refinement.py) uses prediction entropy to find uncertain pixels or voxels near a boundary. It estimates local noise and contrast, filters the selected part of the image and runs the same network again. Only predictions inside the selected region can change. Compare **C with A** and **D with B** to isolate the effect of the second pass.

## Train and evaluate

**1. Prepare the scans.** Follow the [dataset notes](DATASET_NOTES.md) to verify subject IDs, annotation sources, coordinates, label values and spatial calibration. Keep scans, reviews, contours and generated files local. The [CSV templates](data/templates/) contain headers only.

```powershell
python scripts/inventory.py data/cubs --out data/cubs_inventory.csv
python scripts/inventory.py data/segthy --out data/segthy_inventory.csv
Copy-Item data/templates/cubs_manifest_template.csv data/cubs_manifest.csv
Copy-Item data/templates/segthy_manifest_template.csv data/segthy_manifest.csv
```

Run only the commands for the dataset you have. Fill in one row per scan before creating the split. Use the same subject ID for both sides and all visits.

**2. Check the split and overlays.** The PowerShell example uses CUBS. Set `$task = "segthy"` for the 3D experiment.

```powershell
$task = "cubs"
$split = "data/${task}_split.csv"
python scripts/make_splits.py --manifest "data/${task}_manifest.csv" --out $split --seed 42
python scripts/inspect_dataset.py --task $task --manifest $split --out "runs/${task}_checks"
```

Review `checks.csv` and the overlays. For SegThy, also inspect the complete volume and label alignment in a multiplanar viewer. Resolve failures and freeze the subject split before training.

**3. Train the baseline.** The checkpoint with the highest mean validation Dice across subjects becomes `best.pt`. Append `--resume` to continue from `last.pt` with identical settings. Use a fresh directory for each new experiment.

```powershell
python train.py --task $task --manifest $split --out "runs/$task" --config configs/experiment.yaml
```

**4. Evaluate once on the held-out subjects.** Finalize settings on development data first.

```powershell
python compare.py --task $task --manifest $split --checkpoint "runs/$task/best.pt" --out "runs/${task}_comparison"
```

For dual-wall training, follow the [review protocol](dual_wall/README.md) from the cloned `dual_wall` directory. Proposals use existing annotations and are for training review only. Validation and test traces require independent readers. Keep a separate checksum record of approved contour files. The current dual-wall checkpoint check omits their contents.

## Read the results

| Output | What to look for |
| --- | --- |
| `per_case_metrics.csv` | Dice, IoU, surface Dice, mean symmetric surface distance, 95th-percentile Hausdorff distance and runtime for each scan and method |
| `subjects.csv` | Average across scans for each subject |
| `summary.csv` | Subject means, defined and paired counts, differences from A and bootstrap intervals when available |
| `panels/` | Initial prediction, uncertainty, selected region and final prediction for C and D |
| `run.json` | Checkpoint and input hashes, epoch, device and configuration |

Check the distance unit before comparing results. Uncalibrated images use pixels. Calibrated scans use millimetres. A SegThy panel shows one slice, while the metrics cover the full volume.

## From contours to vessel-wall volume

[Zhou et al. (IEEE Transactions on Medical Imaging, 2020)](https://doi.org/10.1109/TMI.2020.2975231) combined a 3D Voxel-FCN with continuous max-flow refinement. CARVE uses a different model and refinement method.

The [volume evaluator](src/cain.py) accepts nested 3D regions on a verified common grid. It subtracts the expert wall voxel count from the predicted count and multiplies by voxel volume to report signed error in mm³. To answer the original research question, we still need matched expert and predicted inner and outer contours, then an analysis of how errors vary along the artery and around the bifurcation.

[Technical report](TECHNICAL_REPORT.md) · [Experiment settings](configs/experiment.yaml) · [Tests](tests/) · [MIT license](LICENSE)
