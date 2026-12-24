"""Predict native contours, strip mask and vertical thickness for a calibrated scan."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cache_profiles import digest
from scripts.predict_interfaces import locate_edges
from src.interfaces import locator, rasterize
from src.io import read_array
from src.observers import refine
from src.subpixel import load_model, native_strip, offsets


def predict(image, spacing, models, checkpoint=None):
    base = models / "farwall.pt"
    middle = models / "interfaces.pt"
    bundle = torch.load(middle, map_location="cpu", weights_only=True)
    ck = torch.load(checkpoint or models / "subpixel.pt", map_location="cpu", weights_only=True)
    if digest(base) != bundle["locator"] or digest(middle) != ck["baseline"]:
        raise ValueError("Incompatible upstream checkpoint")
    image, edges = locate_edges(image, spacing, locator(base), bundle)
    edges = edges.astype("f")
    h, w = image.shape
    strip = native_strip(image, edges, spacing)
    x = np.pad(strip, ((0, 0), (0, max(0, 800 - w))), mode="edge")
    pred = offsets(load_model(ck), torch.from_numpy(x[None]))[0, :, :w]
    refined = refine(edges, pred, spacing, **ck["settings"])
    if not np.isfinite(refined).all() or (refined[1] <= refined[0]).any():
        raise ValueError("Invalid interface estimates")
    return rasterize(refined, h), refined


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--spacing", required=True, type=float, help="Verified isotropic mm per pixel")
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    mask, bounds = predict(read_array(args.image), args.spacing, args.models, args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=False)
    Image.fromarray(mask.astype("uint8") * 255).save(args.out / "mask.png")
    columns = np.column_stack(
        [np.arange(mask.shape[1]), bounds.T, (bounds[1] - bounds[0]) * args.spacing]
    )
    np.savetxt(
        args.out / "interfaces.csv",
        columns,
        delimiter=",",
        header="x_px,li_y_px,ma_y_px,thickness_mm",
        comments="",
        fmt=["%d", "%.7f", "%.7f", "%.7f"],
    )
