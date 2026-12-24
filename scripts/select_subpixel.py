"""Select subpixel corrections on validation scans with matched ablations."""

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.select_observers import score
from scripts.train_interfaces import indices
from src.subpixel import load_model, offsets


def select(args):
    torch.set_num_threads(4)
    meta = json.loads((args.cache / "index.json").read_text())
    ck = torch.load(args.model, weights_only=True, map_location="cpu")
    if (
        ck["archive"] != meta["archive"]
        or ck["baseline"] != meta["baseline_sha256"]
        or ck["origin"] != meta["origin"]
    ):
        raise ValueError("Incompatible weights or cache")
    ids = indices(meta["rows"], "val")
    rows = [meta["rows"][i] for i in ids]
    base = np.load(args.cache / "baseline.npy")[ids]
    refs = np.load(args.cache / "val_native.npy")
    x = torch.from_numpy(np.load(args.cache / "strips.npy", mmap_mode="r")[ids])
    model = load_model(ck)
    coarse, pred = offsets(model, x, include_coarse=True)
    trials = []
    for weight, sigma, scale in product(
        (1.0, 0.75, 0.5, 0.25), (0, 4, 8, 12, 16, 24), (0.98, 1.0, 1.02, 1.04)
    ):
        settings = {"weight": weight, "sigma": sigma, "scale": scale}
        trials.append({"settings": settings, "dice": score(settings, base, pred, rows, refs)})
    best = max(trials, key=lambda r: r["dice"])
    if "geometry_from" in ck:
        # Hold validation-selected smoothing fixed, then decouple shift and width.
        sigma = best["settings"]["sigma"]
        for center, weight, scale in product(
            (0.25, 0.5, 0.75, 1.0), (0.25, 0.5, 0.75, 1.0), (0.98, 1.0, 1.02, 1.04)
        ):
            if center == weight:
                continue
            settings = {"weight": weight, "center_weight": center, "sigma": sigma, "scale": scale}
            trials.append({"settings": settings, "dice": score(settings, base, pred, rows, refs)})
        best = max(trials, key=lambda r: r["dice"])
    ck["settings"] = best["settings"]
    ck["validation"] = best["dice"]
    ablations = {
        name: score(ck["settings"], base, p, rows, refs)
        for name, p in [("no_correction", np.zeros_like(pred)), ("coarse", coarse), ("full", pred)]
    }
    print(best, ablations, flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    filename = "geometry.pt" if "geometry_from" in ck else "subpixel.pt"
    torch.save(ck, args.out / filename)
    (args.out / "selection.json").write_text(
        json.dumps({"best": best, "matched": ablations, "trials": trials}, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "cache", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    select(p.parse_args())
