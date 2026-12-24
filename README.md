# CARVE

**Carotid ultrasound segmentation, reader disagreement and vessel-wall measurement**

Take one column of a carotid ultrasound image. Suppose an expert marks the far wall from row 200 through 207 and a model marks rows 201 through 208. Both strips are eight pixels thick. They overlap in seven pixels, so Dice is **0.875**, even though the thickness error is **zero**.

Now keep the inner edge fixed and move only the outer edge by one pixel. Dice rises to **0.941**, but the model overestimates thickness by **12.5%**. Which prediction would you prefer if you were tracking a change in the artery over time?

That question motivates CARVE. We compare automated contours with expert tracings, measure how readers disagree and study how boundary errors affect thickness and volume. The main experiment uses longitudinal **2D B-mode ultrasound** from the Carotid Ultrasound Boundary Study (CUBS). A separate 3D pipeline measures wall volume when paired inner and outer contours are available.

**Can unlabelled ultrasound and additional readers improve the contours?** We trained an encoder to reconstruct hidden ultrasound patches, then taught it to predict both A1's tracing and the mean of available readers. Across 432 test scans from 218 participants, Dice moved from **85.86% to 85.87%**. The paired interval includes zero. Mean absolute thickness error fell from 0.1485 to 0.1473 mm. The 90% mean target remains open.

[Pretraining and consensus](results/consensus.md) · [Global recovery](results/recovery.md) · [Error analysis and reader agreement](results/geometry.md) · [Run a prediction](#run-the-project)

## Follow one scan through CARVE

Start with a longitudinal scan and its verified isotropic spacing in millimetres per pixel. The model traces two interfaces along the far wall.

- **LI** is the lumen–intima interface, where the blood-filled lumen meets the wall.
- **MA** is the media–adventitia interface, the deeper boundary of the intima–media complex.

Scan columns run left to right. Rows increase downward. At column $x$, the predicted vertical thickness is

$$t(x) = s \left[y_{MA}(x) - y_{LI}(x)\right],$$

where $s$ is the pixel spacing. The calculation uses continuous coordinates. For overlap scoring we fill the integer rows between the two traces. This distinction matters when a tiny displacement moves a contour across a pixel centre.

```mermaid
flowchart TD
  A["B-mode image"] --> B["Residual U-Net · wall probability"]
  B --> C["Estimate the far-wall centre"]
  A --> D["Sample calibrated intensity profiles"]
  C --> D
  S["Pixel spacing"] --> D
  D --> E["Two 1D networks · initial LI and MA"]
  E --> F["Sample both interfaces at every native column"]
  A --> F
  S --> F
  F --> G["Shared encoder · reader-specific offsets"]
  G --> H["Ordered LI and MA · mask and thickness"]
  G --> I["Predicted reader disagreement in mm"]
  E --> J["Original rows around LI and MA"]
  A --> J
  J --> K["Coarse correction at every column"]
  K --> L["Resample at half-pixel intervals"]
  J --> L
  L --> M["Fine correction · ordered LI and MA"]
```

The last stage has two alternatives. Use [subpixel refinement](results/subpixel.md) for the default thickness measurements. Use [multi-observer refinement](results/observers.md) when you also need an estimate of reader disagreement.

### 1. Where is the far wall?

The [locator](src/farwall.py) processes a 256 × 320 image. It keeps the full width, excludes the top quarter and rearranges each 4 × 4 neighbourhood into feature channels. A vertical coordinate supplies depth information. The encoder and decoder combine context across the image with local features. The refinement pipeline averages logits from the image and its horizontal reflection before locating the wall.

### 2. Where do the two interfaces lie?

The [calibrated model](src/interfaces.py) samples 49 intensity values at 0.075 mm intervals around the predicted centre at 320 positions. One network reads intensity and wall probability. The other reads intensity and its vertical derivative. Each predicts a centre and a positive thickness. The two estimates are averaged, the thickness is scaled by 1.04 and the results are mapped back to the native raster. [Read the two-stage study](results/interfaces.md).

### 3. How do we refine each interface?

The [coarse-to-fine stage](#what-happens-between-pixel-rows) reads the original pixel rows twice, updating the sampling location after the first pass. For disagreement estimates, the following branch learns separate corrections for each tracing session.

The [multi-observer stage](src/observers.py) goes back to the original scan. At **every native column**, it samples 49 values around each predicted interface at **0.0375 mm** intervals. Interpolation gives the model a finer sampling grid. The acquired ultrasound resolution stays unchanged.

The resulting 102 channels contain 98 intensity samples, local thickness, depth, spacing and an image-width indicator. A stride-two 1D convolution feeds five residual blocks with dilations 1, 2, 4, 8 and 2. The output layer restores two neighbouring columns per encoded position. Four heads predict a centre correction and a log thickness adjustment for each tracing session. Positive thickness preserves the LI–MA order. Two additional outputs estimate reader disagreement, one per interface.

## Why learn from several tracings?

A weak echo can make a boundary ambiguous. Two readers may choose different positions, and the same reader can change their mind on a second pass. CARVE keeps those distinctions in the training data.

| Reference | Eligible training scans | Role |
| --- | ---: | --- |
| Manual-A1 | 1,408 | Primary target and fixed evaluation reference |
| Manual-A1′ | 1,406 | Repeat session by A1 |
| Manual-A2 | 1,401 | Additional observer |
| Manual-A3 | 502 | Additional observer where available |

Each head learns only from columns spanned by that session’s valid traces. For the disagreement target we average the available A1 sessions first, then compute the mean absolute distance between distinct reader pairs at each interface. A column needs at least two readers for this target. The reader-specific heads can still learn from a single tracing.

During training, high disagreement reduces the weight of the boundary loss. A separate regression loss teaches the network to predict disagreement from the scan. Inference uses the A1 head and requires no manual labels. [Training objectives and ablations](results/observers.md)

## How to read a prediction

Both calibrated refinement commands write two files in a new directory.

| Output | Interpretation |
| --- | --- |
| `mask.png` | Native-size binary image. White pixels form the predicted far-wall strip. |
| `interfaces.csv` | One row per image column with coordinates and vertical thickness. The multi-observer model adds predicted disagreement. |

In the CSV, plot `li_y_px` and `ma_y_px` against `x_px` with the image origin at the top left. For the multi-observer output, compare `thickness_mm` with `li_disagreement_mm` and `ma_disagreement_mm`. A narrow wall with a large predicted disagreement deserves a closer look at the original echo.

**Interpretation limits.** The disagreement outputs estimate variation between tracings. They are not confidence intervals or probabilities of error. The estimates tend to understate disagreement, especially in the highest predicted quartile. The model returns a strip across the full width, but evaluation covers only Manual-A1’s annotated columns. Predictions outside that span are unverified. CARVE is research software and has no clinical validation.

## What improved, and what stayed difficult?

| Model | Mean test Dice | Question |
| --- | ---: | --- |
| [Pilot residual U-Net](results/README.md) | 33.38% | Can local patches identify the thin far-wall strip? |
| [Full-cohort locator](results/full.md) | 83.90% | Does full-width context reduce false positives? |
| [Calibrated interface model](results/interfaces.md) | 85.46% | Does sampling the original scan improve boundary placement? |
| [High-resolution A1-only control](models/observer_control.pt) | 85.56% | What changes with the same architecture and only A1 supervision? |
| [Multi-observer refinement](results/observers.md) | 85.55% | Does finer sampling with several readers improve agreement with A1? |
| [Column transformer](results/columns.md) | 84.87% | Can a single network infer both boundaries from pixels alone? |
| [Native coarse-to-fine refinement](results/subpixel.md) | 85.67% | Does resampling around a learned correction improve both boundaries? |
| [Geometry fine-tuning](results/geometry.md) | 85.71% | What happens if we penalize centre and relative thickness errors separately? |
| [Feature pyramid and recovery](results/recovery.md) | 85.86% | Can a full-width path restore missed wall segments? |
| [Pretrained consensus refinement](results/consensus.md) | **85.87%** | Does learning a reader mean improve agreement with A1? |

These scores use the same 432 held-out scans. The pilot originally reported 35.31% on a 24-scan subset. The table uses its later evaluation on the full test group. Each participant receives equal weight after averaging eligible sides.

The pilot labelled 5.27 times the expert area. The A1 control reduced that ratio to 1.08. The transformer brought it closer to 1.00 at 1.06, yet Dice fell. A model can predict the right amount of tissue and still miss its position.

### What happens between pixel rows?

The [subpixel network](src/subpixel.py) retains 33 original rows around each initial boundary at every column. The first stage looks up to 12 pixels above and below the prediction. The second samples a smaller window around the updated location at half-pixel intervals. It uses intensity values and their differences to adjust the centre and thickness continuously.

On validation, the coarse stage reached 85.49% Dice and the fine stage raised it to 85.56% with the same smoothing settings. On test, the final model improved Dice for 134 participants and reduced it for 84. Precision increased and recall decreased slightly. [See the paired comparison](results/subpixel.md).

### A second approach to locating the wall

The [column transformer](src/columns.py) divides a scan into 64 vertical strips. In each strip, 44 possible depths compete to explain the wall. Each candidate predicts a centre and a positive half-thickness. Two self-attention layers use evidence from across the scan to adjust those estimates. The final curves are the centre minus and plus the half-thickness.

This model needs one checkpoint and works in pixel coordinates. It has no separate locator, calibrated profile sampler or reader-disagreement head. [Training and evaluation](results/columns.md) cover the loss, validation choices and paired comparison.

## Run the project

Use Python 3.12. The published models run on CPU. From the repository root, install the pinned dependencies in a virtual environment.

```bash
git clone https://github.com/nagnitin/CARVE.git
cd CARVE
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell, `.venv\Scripts\activate.bat` in Windows Command Prompt or `source .venv/bin/activate` on Linux and macOS.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Predict on a calibrated scan

Use a longitudinal CUBS-style grayscale or RGB scan. Replace the example spacing with the value verified for that image. Keep the original pixel grid and make sure the far wall lies below the upper quarter of the image.

To run the optional [consensus model](models/consensus.pt) after global recovery, use the command below. The binary mask uses the A1-aligned prediction. The CSV also includes the estimated reader mean and predicted disagreement for both interfaces. The disagreement estimates understate the observed variation and have little ability to rank scans. See the [validation controls and uncertainty analysis](results/consensus.md).

```bash
python scripts/predict_consensus.py scan.tiff --spacing 0.083333 --out runs/consensus_example
```

For [global recovery](results/recovery.md), run the following command. It loads the original locator, the [feature pyramid](models/pyramid.pt), the interface models and the geometry checkpoint. The output directory contains `mask.png` and `interfaces.csv`. The `trigger` column flags local disagreement before smoothing. It does not measure confidence in the entire scan.

```bash
python scripts/predict_recovery.py scan.tiff --spacing 0.083333 --out runs/recovery_example
```

For the original subpixel pipeline, use the following command.

```bash
python scripts/predict_subpixel.py scan.tiff --spacing 0.083333 --out runs/subpixel_example
```

This writes a native-size `mask.png` and `interfaces.csv` with continuous LI and MA coordinates and vertical thickness in millimetres. The command checks the hashes of [farwall.pt](models/farwall.pt) and [interfaces.pt](models/interfaces.pt) before applying [subpixel.pt](models/subpixel.pt). Choose a fresh folder for each run.

For reader disagreement estimates, use the [multi-observer checkpoint](models/observers.pt) through its own command.

```bash
python scripts/predict_observers.py scan.tiff --spacing 0.083333 --out runs/example
```

### Compare models on your own scan

```bash
python scripts/predict_interfaces.py scan.tiff --spacing 0.083333 --out runs/previous.png
python scripts/predict_farwall.py scan.tiff --checkpoint models/farwall.pt --out runs/locator.png
python scripts/predict_columns.py scan.tiff --out runs/columns_example
python scripts/predict_subpixel.py scan.tiff --spacing 0.083333 --checkpoint models/geometry.pt --out runs/geometry_example
```

The locator and transformer can run without verified spacing. The transformer writes a native-size binary mask (`wall.png`) and continuous pixel coordinates (`edges.csv`). Physical thickness measurements require verified spacing.

### Inspect research data and run the baselines

```bash
python app.py
node tests/reference.test.js
```

Open the [local console](http://127.0.0.1:8765) after starting the server. Run the optional Node.js check in a second terminal. The viewer needs a prepared CUBS training split for scan previews. It supports the [baseline experiments](BASELINES.md) and reviewed dual-wall workflow. Use the Python commands above for the released refinement models.

## From a 2D strip to a 3D measurement

A 2D far-wall trace covers one part of the vessel. To measure vessel-wall volume we need the filled lumen and outer vessel interiors on a common calibrated 3D grid. For nested regions,

$$V_{wall} = (N_{outer}-N_{lumen})\,s_x s_y s_z.$$

The [3D workflow](WALL_VOLUME.md) reports signed volume error, disagreement volume and slice-level contributions for the common carotid artery and bifurcation. It can train a three-class model or compare independent predictions. The [synthetic tube experiment](BASELINES.md#why-overlap-alone-can-be-misleading) shows how a high overlap score can hide a large volume error. Validation on real paired 3D contours remains open.

## Data, methods and further reading

- [CUBS v1 on Mendeley Data](https://doi.org/10.17632/fpv535fss7.1) contains the scans, calibration factors and manual and computerized tracings. See [Meiburger et al., 2021](https://doi.org/10.1016/j.ultrasmedbio.2021.03.022) for the multicentre study.
- [Zhou et al., 2020](https://doi.org/10.1109/TMI.2020.2975231) motivates the 3D volume question. CARVE uses a different architecture and has not replicated their CAIN study.
- [Dataset notes](DATASET_NOTES.md) · [Dual-wall review protocol](dual_wall/README.md) · [Technical history](TECHNICAL_REPORT.md) · [Tests](tests/) · [MIT license](LICENSE)

Keep scans, individual contours, review records and participant-level predictions local. The repository contains code, model weights and aggregate research outputs.
