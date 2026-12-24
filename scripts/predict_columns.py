"""Predict native LI/MA pixel coordinates and a binary strip from a single image."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.select_columns import decode
from src.columns import native_edges, prepare_image
from src.interfaces import rasterize
from src.io import read_array
from src.preprocess import normalize_image


def predict_scan(image, checkpoint, out):
    if image.ndim == 3 and image.shape[-1] == 3:
        image = image @ [0.299, 0.587, 0.114]
    if image.ndim != 2:
        raise ValueError("Expected a grayscale or RGB scan")
    batch = torch.from_numpy(prepare_image(normalize_image(image))[None])
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    edges = native_edges(decode(bundle, batch)[0], image.shape)
    if not np.isfinite(edges).all() or (edges[1] <= edges[0]).any():
        raise ValueError("Invalid interface coordinates")
    strip = rasterize(edges, len(image))
    out.mkdir(parents=True, exist_ok=False)
    Image.fromarray(strip.astype("uint8") * 255).save(out / "wall.png")
    np.savetxt(
        out / "edges.csv",
        np.column_stack((np.arange(image.shape[1]), edges.T)),
        fmt=["%d", "%.6f", "%.6f"],
        delimiter=",",
        header="x,li_y_px,ma_y_px",
        comments="",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--checkpoint", type=Path, default=Path("models/columns.pt"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    predict_scan(read_array(a.image), a.checkpoint, a.out)
