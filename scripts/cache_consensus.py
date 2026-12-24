"""Generate training and validation profiles using frozen pyramid recovery."""

import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cache_profiles import digest
from scripts.predict_recovery import Pipeline
from scripts.prepare_full import read
from scripts.train_interfaces import indices
from src.consensus import DEPTH, profiles
from src.observers import annotations
from src.recovery import recover


def build(args):
    torch.set_num_threads(5)
    meta = json.loads((args.cache / "index.json").read_text())
    path = args.models / "pyramid.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not digest(args.archive) == meta["archive"] == ck["config"]["archive"]
        or meta["origin"] != 0
    ):
        raise ValueError("Mismatched cohort")
    pipe = Pipeline(args.models, ck)
    ids = np.concatenate([indices(meta["rows"], s) for s in ("train", "val")])
    rows = [meta["rows"][i] for i in ids]
    args.out.mkdir(parents=True, exist_ok=False)
    n = len(rows)
    x = np.lib.format.open_memmap(
        args.out / "x.npy", mode="w+", dtype="f", shape=(n, DEPTH + 3, 800)
    )
    y = np.full((n, 4, 2, 800), np.nan, dtype="f")
    base = np.zeros((n, 2, 800), dtype=float)
    refs = np.full_like(base, np.nan)
    with ZipFile(args.archive) as z:
        for start in range(0, n, 16):
            group = rows[start : start + 16]
            images, masks, spacings = zip(
                *(read(z, meta["root"], r["case"], 0) for r in group), strict=True
            )
            for j, pair in enumerate(pipe.branches(images, spacings)):
                i = start + j
                row = rows[i]
                image, mask, sp = images[j], masks[j], spacings[j]
                h, w = image.shape
                e, _ = recover(*pair, **ck["recovery"])
                strip = profiles(image, e, sp)
                x[i] = np.pad(strip, ((0, 0), (0, 800 - w)), mode="edge")
                base[i, :, :w] = e
                if row["split"] == "train":
                    y[i, :, :, :w] = (annotations(z, meta["root"], row, 0) - e) * sp
                else:
                    binary = mask == 1
                    top = np.where(binary.any(0), binary.argmax(0), h)
                    bottom = np.where(binary.any(0), h - 1 - binary[::-1].argmax(0), -1)
                    refs[i, :, :w] = np.where((mask >= 0).any(0), np.stack([top, bottom]), np.nan)
            if start % 160 == 0:
                print(start, n, flush=True)
    x.flush()
    for name, array in [("targets", y), ("base", base), ("refs", refs)]:
        np.save(args.out / (name + ".npy"), array)
    meta.update(rows=rows, pyramid=digest(path))
    (args.out / "index.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--models", type=Path, default=Path("models"))
    for k in ("cache", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    build(p.parse_args())
