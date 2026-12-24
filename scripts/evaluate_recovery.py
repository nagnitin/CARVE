"""Calibrate recovery on validation or compare a locked model on test subjects."""

import argparse
import json
import sys
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cache_profiles import digest
from scripts.compare_interfaces import aggregate
from scripts.compare_subpixel import a1, distribution
from scripts.predict_recovery import Pipeline
from scripts.prepare_full import read
from scripts.score_full import overlap
from scripts.train_full import signature
from scripts.train_interfaces import counts, indices
from src.engine import write_csv
from src.interfaces import rasterize
from src.recovery import recover


def batches(args, meta, pipe, part):
    rows = meta["rows"]
    ids = indices(rows, part)
    with ZipFile(args.archive) as z:
        for start in range(0, len(ids), 16):
            group = [rows[i] for i in ids[start : start + 16]]
            samples = [read(z, meta["root"], r["case"], 0) for r in group]
            images, masks, spacings = zip(*samples, strict=True)
            outputs = pipe.branches(images, spacings)
            for r, pair, mask, sp in zip(group, outputs, masks, spacings, strict=True):
                truth = a1(z, meta["root"] + "SEGMENTATIONS/Manual-A1/" + r["case"], mask.shape[1])
                yield r, pair, mask, truth, sp
            if start % 128 == 0:
                print(part, start, len(ids), flush=True)


def select(args, meta, pipe, ck):
    options = [
        {"threshold": t, "blend": b}
        for t, b in product((12, 8, 6, 4, 3, 2), (0.0, 0.15, 0.3, 0.5, 0.75))
    ]
    scores = {}
    for r, pair, _, truth, _sp in batches(args, meta, pipe, "val"):
        ref = np.stack([np.ceil(truth[0]), np.floor(truth[1])])
        predictions = [pair[0], pair[1]] + [recover(*pair, **s)[0] for s in options]
        values = []
        for edges in predictions:
            hit, p, t = counts(edges, ref)
            values.append(2 * hit / (p + t))
        scores.setdefault(r["subject"], []).append(values)
    mean = np.mean([np.mean(v, axis=0) for v in scores.values()], axis=0)
    trials = [dict(**s, dice=float(d)) for s, d in zip(options, mean[2:], strict=True)]
    best = int(mean[2:].argmax())
    record = {
        "control": float(mean[0]),
        "global_only": float(mean[1]),
        "selected": trials[best],
        "trials": trials,
    }
    print(trials[best], mean[:2])
    ck.update(recovery=options[best], upstream=pipe.hashes, validation=float(mean[best + 2]))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "selection.json").write_text(json.dumps(record, indent=2) + "\n")
    torch.save(ck, args.out / "pyramid.pt")


def compare(args, meta, pipe, ck):
    settings = ck["recovery"]
    pairs = []
    for row, pair, mask, truth, sp in batches(args, meta, pipe, "test"):
        edges, trigger = recover(*pair, **settings)
        valid = np.isfinite(truth).all(0)
        r = {
            "subject": row["subject"],
            "case": row["case"],
            "triggered": int(trigger.sum()),
            "triggered_in_span": int(trigger[valid].sum()),
        }
        gated = recover(*pair, threshold=settings["threshold"], blend=0.0)[0]
        for name, e in [
            ("previous", pair[0]),
            ("global", pair[1]),
            ("gated", gated),
            ("refined", edges),
        ]:
            metrics = overlap(rasterize(e, len(mask)), mask)
            err = e[:, valid] - truth[:, valid]
            metrics["center_mae_px"] = np.abs(err.mean(0)).mean()
            metrics["thickness_mae_mm"] = np.abs(err[1] - err[0]).mean() * sp
            r.update({name + "_" + k: v for k, v in metrics.items()})
        pairs.append(r)
    keys = ("dice", "iou", "precision", "recall", "area_ratio", "center_mae_px", "thickness_mae_mm")
    summary = aggregate(pairs, keys)
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "per_scan.csv", pairs)
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / "distribution.csv", distribution(pairs, ("geometry", "recovery")))
    ablations = []
    for name in ("global", "gated", "refined"):
        matched = [
            {
                "subject": r["subject"],
                "previous_dice": r["previous_dice"],
                "refined_dice": r[name + "_dice"],
            }
            for r in pairs
        ]
        ablations.append(dict(branch=name, **aggregate(matched, ("dice",))[0]))
    write_csv(args.out / "branches.csv", ablations)
    report = {
        "archive": meta["archive"],
        "pyramid": digest(args.checkpoint),
        "upstream": pipe.hashes,
        "recovery": settings,
        "epoch": ck["epoch"],
        "validation": ck["validation"],
        "scans_triggered": sum(r["triggered"] > 0 for r in pairs),
        "scans_triggered_in_span": sum(r["triggered_in_span"] > 0 for r in pairs),
    }
    (args.out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(summary[0])


def run(args):
    torch.set_num_threads(4)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    meta = json.loads((args.cache / "index.json").read_text())
    config = ck["config"]
    if (
        config.get("architecture") != "pyramid"
        or "pilot_digest" in config
        or config["digest"] != signature(args.cache)
        or meta["origin"] != 0
        or not digest(args.archive) == meta["archive"] == config["archive"]
    ):
        raise ValueError("Incompatible checkpoint, archive or cohort")
    if (args.mode == "compare") != ("recovery" in ck):
        raise ValueError("Select on an uncalibrated checkpoint and compare only after selection")
    pipe = Pipeline(args.models, ck)
    (compare if args.mode == "compare" else select)(args, meta, pipe, ck)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("select", "compare"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("--models", type=Path, default=Path("models"))
    for k in ("cache", "checkpoint", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    run(parser.parse_args())
