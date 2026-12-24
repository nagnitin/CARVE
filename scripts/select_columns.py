"""Choose translation averaging, smoothing and thickness on validation subjects."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_columns import predict, validate
from scripts.train_interfaces import indices
from src.columns import ColumnTransformer

SHIFTS = {"direct": (0,), "mirror": (0,), "phase": (0, -2, 2, 4), "dense": tuple(range(-4, 4))}


def views(model, images, mode):
    for shift in SHIFTS[mode]:
        a = images.roll(shift, 1)
        if shift:
            a[:, slice(0, shift) if shift > 0 else slice(shift, None)] = 0
        yield predict(model, a) - shift
        if mode != "direct":
            yield predict(model, a.flip(2))[:, :, ::-1] - shift


def calibrate(edges, sigma, thickness, bias):
    if sigma:
        edges = gaussian_filter1d(edges, sigma, axis=-1, mode="nearest")
    center = edges.mean(1, keepdims=True)
    return center + bias + (edges - center) * thickness


def decode(bundle, images):
    model = ColumnTransformer()
    model.load_state_dict(bundle["model"])
    settings = bundle["decoder"].copy()
    outputs = list(views(model, images, settings.pop("mode")))
    return calibrate(np.mean(outputs, axis=0), **settings)


def select(args):
    torch.set_num_threads(4)
    meta = json.loads((args.cache / "index.json").read_text())
    bundle = torch.load(args.model, map_location="cpu", weights_only=True)
    if bundle["archive"] != meta["archive"]:
        raise ValueError("Archive mismatch")
    model = ColumnTransformer()
    model.load_state_dict(bundle["model"])
    ids = indices(meta["rows"], "val")
    rows = [meta["rows"][i] for i in ids]
    images = torch.from_numpy(np.load(args.cache / "images.npy", mmap_mode="r")[ids])
    refs = np.load(args.cache / "reference.npy", mmap_mode="r")[ids]
    candidates = []
    for mode in SHIFTS:
        edges = np.mean(list(views(model, images, mode)), axis=0)
        for sigma in (0, 0.65, 1.3):
            for thickness in (1.0, 0.96, 1.04, 1.08):
                for bias in (0, -0.25, 0.25):
                    params = {"sigma": sigma, "thickness": thickness, "bias": bias}
                    score = validate(calibrate(edges, **params), rows, refs)
                    candidates.append(dict(mode=mode, **params, dice=score))
        print(max(candidates[-36:], key=lambda r: r["dice"]), flush=True)
    best = max(candidates, key=lambda r: r["dice"]).copy()
    bundle["decoded_val_dice"] = best.pop("dice")
    bundle["decoder"] = best
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(bundle, args.out / "columns.pt")
    (args.out / "validation.json").write_text(json.dumps(candidates, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "model", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    select(parser.parse_args())
