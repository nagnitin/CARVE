"""Compare with frozen recovery on A1 and quantify agreement with multiple readers."""

import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cache_profiles import digest
from scripts.compare_interfaces import aggregate
from scripts.compare_subpixel import a1, distribution
from scripts.predict_consensus import ConsensusPipeline
from scripts.prepare_full import read
from scripts.score_full import overlap
from scripts.train_full import signature
from scripts.train_interfaces import indices
from src.consensus import consensus
from src.engine import write_csv
from src.interfaces import rasterize
from src.observers import annotations


def compare(args):
    torch.set_num_threads(4)
    meta = json.loads((args.cache / "index.json").read_text())
    pipeline = ConsensusPipeline(args.models)
    ck = pipeline.ck
    if (
        meta["origin"] != 0
        or not ck["archive"] == meta["archive"] == digest(args.archive)
        or signature(args.cache) != pipeline.control["config"]["digest"]
    ):
        raise ValueError("Incompatible archive or split")
    rows = [meta["rows"][i] for i in indices(meta["rows"], "test")]
    pairs = []
    shared = []
    calibration = []
    with ZipFile(args.archive) as z:
        for start in range(0, len(rows), 16):
            group = rows[start : start + 16]
            images, masks, spacings = zip(
                *(read(z, meta["root"], r["case"], 0) for r in group), strict=True
            )
            outputs = pipeline.batch(images, spacings)
            for r, mask, sp, (old, new, avg, u) in zip(
                group, masks, spacings, outputs, strict=True
            ):
                h, w = mask.shape
                truth = a1(z, meta["root"] + "SEGMENTATIONS/Manual-A1/" + r["case"], w)
                valid = np.isfinite(truth).all(0)
                pair = {"subject": r["subject"], "case": r["case"]}
                for name, edges in [("previous", old), ("refined", new)]:
                    metrics = overlap(rasterize(edges, h), mask)
                    err = edges[:, valid] - truth[:, valid]
                    metrics["center_mae_px"] = np.abs(err.mean(0)).mean()
                    metrics["thickness_mae_mm"] = np.abs(err[1] - err[0]).mean() * sp
                    pair.update({name + "_" + k: v for k, v in metrics.items()})
                pairs.append(pair)
                # Read auxiliary annotations only after both pipelines have predicted.
                y = torch.from_numpy(annotations(z, meta["root"], r, 0)[None])
                target, dispersion = consensus(y)
                target = target[0].numpy()
                obs = dispersion[0].numpy() * sp
                v = np.isfinite(target).all(0)
                if v.any():
                    shared.append(
                        {
                            "subject": r["subject"],
                            "previous_mae_mm": np.abs(old[:, v] - target[:, v]).mean() * sp,
                            "refined_mae_mm": np.abs(avg[:, v] - target[:, v]).mean() * sp,
                        }
                    )
                    calibration.append((u[:, v].mean(), obs[:, v].mean()))
            print(start, len(rows), flush=True)
    metrics = (
        "dice",
        "iou",
        "precision",
        "recall",
        "area_ratio",
        "center_mae_px",
        "thickness_mae_mm",
    )
    summary = aggregate(pairs, metrics)
    bands = []
    for i, values in enumerate(np.array_split(np.array(sorted(calibration)), 4)):
        bands.append(
            {
                "quartile": i + 1,
                "scans": len(values),
                "predicted_mm": values[:, 0].mean(),
                "observed_mm": values[:, 1].mean(),
            }
        )
    record = {
        "control": ck["pyramid"],
        "checkpoint": digest(args.models / "consensus.pt"),
        "archive": ck["archive"],
        "epoch": ck["epoch"],
        "validation": ck["validation"],
        "settings": ck["settings"],
        "mix": ck["mix"],
    }
    args.out.mkdir(parents=True, exist_ok=False)
    for key, data in [
        ("summary", summary),
        ("per_scan", pairs),
        ("disagreement", bands),
        ("reader_mean", aggregate(shared, ("mae_mm",))),
        ("distribution", distribution(pairs, ("recovery", "consensus"))),
    ]:
        write_csv(args.out / (key + ".csv"), data)
    (args.out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print(summary[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--models", type=Path, default=Path("models"))
    for k in ("cache", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    compare(p.parse_args())
