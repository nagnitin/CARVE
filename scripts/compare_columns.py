"""Compare a frozen transformer with the A1 control on identical CUBS subjects."""

import argparse
import csv
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cache_profiles import digest
from scripts.compare_interfaces import aggregate
from scripts.prepare_full import read
from scripts.score_full import overlap
from scripts.select_columns import decode
from scripts.train_interfaces import indices
from src.columns import native_edges
from src.engine import write_csv
from src.interfaces import rasterize


def match(rows, scores):
    prior = {r["case"]: r for r in scores}
    if (
        len(prior) != len(scores)
        or len(rows) != len(scores)
        or set(prior) != {r["case"] for r in rows}
        or any(r["subject"] != prior[r["case"]]["subject"] for r in rows)
    ):
        raise ValueError("Unpaired scans or subjects")
    return prior


def compare(args):
    torch.set_num_threads(4)
    meta = json.loads((args.cache / "index.json").read_text())
    run = json.loads((args.baseline / "run.json").read_text())
    bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not (
        bundle["archive"] == meta["archive"] == run["archive"] == digest(args.archive)
        and run["single"] == digest(args.control)
    ):
        raise ValueError("Archive or baseline mismatch")
    ids = indices(meta["rows"], "test")
    rows = [meta["rows"][i] for i in ids]
    with (args.baseline / "single_scans.csv").open(encoding="utf8") as f:
        prior = match(rows, list(csv.DictReader(f)))
    images = np.load(args.cache / "images.npy", mmap_mode="r")
    predictions = decode(bundle, torch.from_numpy(images[ids]))
    pairs = []
    with ZipFile(args.archive) as z:
        for row, pair in zip(rows, predictions, strict=True):
            case = row["case"]
            _, mask, _ = read(z, meta["root"], case, 0)
            bounds = native_edges(pair, mask.shape)
            scores = overlap(rasterize(bounds, len(mask)), mask)
            # The control was the refined arm in the previous comparison.
            pairs.append(
                dict(
                    subject=row["subject"],
                    case=case,
                    **{"previous_" + k: float(prior[case]["refined_" + k]) for k in scores},
                    **{"refined_" + k: v for k, v in scores.items()},
                )
            )
    summary = aggregate(pairs)
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "per_scan.csv", pairs)
    write_csv(args.out / "summary.csv", summary)
    record = {
        "control": run["single"],
        "transformer": digest(args.checkpoint),
        "archive": meta["archive"],
        "epoch": bundle["epoch"],
        "decoder": bundle["decoder"],
        "validation": bundle["decoded_val_dice"],
    }
    (args.out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print(summary[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--control", type=Path, default=Path("models/observer_control.pt"))
    for key in ("cache", "baseline", "checkpoint", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    compare(parser.parse_args())
